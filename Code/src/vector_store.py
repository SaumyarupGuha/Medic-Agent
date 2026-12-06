"""
Dense Semantic Vector Store Subsystem (DSVI)
============================================
* Dense retrieval with BAAI/bge-small-en-v1.5 (384-d), L2-normalised embeddings and a FAISS
  ``IndexFlatIP`` (exact inner-product == cosine similarity on unit vectors). If FAISS is not installed
  the same maths is done with numpy.
* BGE retrieval-instruction prefix on queries (not on documents).
* Persistent embedding cache (.npy + SHA-256 fingerprint + model name) so re-runs are instant and a model
  change invalidates the cache automatically.
* Graceful degradation: if the embedding model cannot be loaded (offline machine, model hub blocked,
  ``RAG_OFFLINE=1``) the store falls back to Okapi BM25 lexical retrieval. ``backend`` always says which
  path is active, and that string is written into every results file.

Environment switches
  RAG_OFFLINE=1        never try to load an embedding model (use BM25)
  RAG_EMBED_MODEL=...  override the embedding model name
"""

import hashlib
import json
import math
import os
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# Fail fast (instead of hanging) when the model hub is unreachable.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

try:  # FAISS is optional at import time; the numpy path is mathematically identical.
    import faiss  # type: ignore
    _HAS_FAISS = True
except Exception:  # pragma: no cover - depends on the environment
    faiss = None
    _HAS_FAISS = False

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_EMBED_MODEL = "BAAI/bge-base-en-v1.5"   # chosen on the dev split: results/retrieval_model_selection.json

# One load attempt per model per process (a failed attempt is remembered, not retried).
_EMBEDDER_CACHE: Dict[str, Dict[str, Any]] = {}


def embed_model_name() -> str:
    return os.environ.get("RAG_EMBED_MODEL", DEFAULT_EMBED_MODEL)


def load_hf_model(factory, model_name: str):
    """Instantiate a Hugging Face model, preferring the local cache.

    A cached model is loaded with ``local_files_only=True`` - no network calls at all. Without this, sentence-transformers
    sends HEAD requests to the hub even for cached models, and on flaky or filtered networks each request is retried with
    back-off, adding minutes per model. Only if the model is not cached is a normal (downloading) load attempted."""
    try:
        return factory(model_name, local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached (or an older library without the argument): download it
        return factory(model_name)


def load_embedder(model_name: Optional[str] = None):
    """Return a SentenceTransformer or None. Never raises; remembers failures."""
    model_name = model_name or embed_model_name()
    if os.environ.get("RAG_OFFLINE") == "1":
        return None
    state = _EMBEDDER_CACHE.get(model_name)
    if state is not None:
        return state["model"]
    model, err = None, None
    try:
        from sentence_transformers import SentenceTransformer
        model = load_hf_model(SentenceTransformer, model_name)
        print(f"  [VectorStore] Loaded embedding model: {model_name}")
    except Exception as e:  # noqa: BLE001 - any failure means "use the fallback"
        err = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
        print(f"  [VectorStore] Embedding model unavailable ({err}); using BM25 fallback.")
    _EMBEDDER_CACHE[model_name] = {"model": model, "error": err}
    return model


# --------------------------------------------------------------------------------------------------
# BM25
# --------------------------------------------------------------------------------------------------
_STOP = frozenset(
    "a an the and or of to in on for with at by from as is are was were be been it this that these those "
    "should must may can will not no any all per than then into over under about which who whom what when "
    "how do does did has have had".split()
)


def tokenize(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if t in _STOP or len(t) < 2:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]  # crude plural stripping keeps the index small and recall high
        out.append(t)
    return out


class BM25Index:
    """Okapi BM25 over chunk title + specialty + section + text."""

    def __init__(self, chunks: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(self._doc_text(c)) for c in chunks]
        self.doc_len = np.array([len(t) for t in self.doc_tokens], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if len(chunks) else 0.0
        self.tf = [Counter(t) for t in self.doc_tokens]
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(chunks)
        self.idf = {w: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    @staticmethod
    def _doc_text(c: Dict[str, Any]) -> str:
        return f"{c.get('title', '')} {c.get('specialty', '')} {c.get('section', '')} {c.get('text', '')}"

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        s = np.zeros(len(self.chunks), dtype=np.float64)
        if not q or not len(self.chunks):
            return s
        for i, tf in enumerate(self.tf):
            denom_norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avgdl or 1.0))
            acc = 0.0
            for w in q:
                f = tf.get(w)
                if f:
                    acc += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (f + denom_norm)
            s[i] = acc
        return s

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:top_k]
        return [(self.chunks[i], float(s[i])) for i in order]


# --------------------------------------------------------------------------------------------------
# Dense index
# --------------------------------------------------------------------------------------------------
class VectorStoreIndex:
    """Dense (FAISS / numpy) index with BM25 fallback. API: ``search(query, top_k) -> [(chunk, score)]``."""

    def __init__(self, chunks: List[Dict[str, Any]] = None, cache_dir: str = None,
                 embedder: Any = None, model_name: Optional[str] = None, use_faiss: bool = True):
        """
        embedder: optional object with ``encode(list[str], normalize_embeddings=True, ...) -> ndarray``.
                  Used by the unit tests to inject a deterministic stub; if omitted the real model is loaded.
        """
        self.chunks = chunks or []
        self.model_name = model_name or embed_model_name()
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index = None
        self.bm25: Optional[BM25Index] = None
        self.error: Optional[str] = None

        if cache_dir is None:
            cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cache")
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

        self.model = embedder if embedder is not None else load_embedder(self.model_name)
        self.use_dense = self.model is not None
        self._use_faiss = bool(use_faiss and _HAS_FAISS)
        if not self.use_dense:
            self.error = (_EMBEDDER_CACHE.get(self.model_name) or {}).get("error") or "offline mode"

        if self.chunks:
            self._build()

    # -- naming ---------------------------------------------------------------------------------
    @property
    def backend(self) -> str:
        if self.use_dense and self.embeddings is not None:
            return "dense-faiss-ip" if self.faiss_index is not None else "dense-numpy"
        return "bm25"

    @property
    def _query_prefix(self) -> str:
        return _BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""

    # -- build ----------------------------------------------------------------------------------
    def _doc_text(self, c: Dict[str, Any]) -> str:
        sec = c.get("section", "")
        head = f"{c.get('title', '')}" + (f" — {sec}" if sec else "")
        return f"{head}: {c.get('text', '')}"

    def _fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.model_name.encode("utf-8"))
        for c in self.chunks:
            h.update(str(c.get("chunk_id", c.get("doc_id", ""))).encode("utf-8"))
            h.update(self._doc_text(c).encode("utf-8"))
        return h.hexdigest()

    def _cache_paths(self) -> Tuple[str, str]:
        slug = re.sub(r"[^A-Za-z0-9]+", "_", self.model_name).strip("_")
        return (os.path.join(self.cache_dir, f"embeddings_{slug}.npy"),
                os.path.join(self.cache_dir, f"embeddings_{slug}.json"))

    def _build(self) -> None:
        self.bm25 = BM25Index(self.chunks)  # always available (fallback + hybrid retrieval)
        if not self.use_dense:
            return

        fp = self._fingerprint()
        npy, meta_path = self._cache_paths()
        loaded = False
        if os.path.exists(npy) and os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("fingerprint") == fp and meta.get("count") == len(self.chunks):
                    arr = np.load(npy)
                    if arr.shape[0] == len(self.chunks):
                        self.embeddings = arr.astype(np.float32)
                        loaded = True
                        print(f"  [VectorStore] Loaded {len(self.chunks)} cached embeddings "
                              f"({self.embeddings.shape[1]}-d).")
            except Exception:
                loaded = False  # corrupt/outdated cache -> re-encode

        if not loaded:
            print(f"  [VectorStore] Encoding {len(self.chunks)} chunks with {self.model_name} ...")
            texts = [self._doc_text(c) for c in self.chunks]
            embs = self.model.encode(texts, normalize_embeddings=True, batch_size=64,
                                     show_progress_bar=False)
            self.embeddings = np.asarray(embs, dtype=np.float32)
            try:
                np.save(npy, self.embeddings)
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump({"fingerprint": fp, "count": len(self.chunks),
                               "dim": int(self.embeddings.shape[1]), "model": self.model_name}, f, indent=2)
            except Exception as e:  # cache is an optimisation only
                print(f"  [VectorStore] Cache write failed: {e}")

        if self._use_faiss:
            self.faiss_index = faiss.IndexFlatIP(int(self.embeddings.shape[1]))
            self.faiss_index.add(np.ascontiguousarray(self.embeddings))

    # -- search ---------------------------------------------------------------------------------
    def encode_query(self, query: str) -> np.ndarray:
        q = self.model.encode([self._query_prefix + query], normalize_embeddings=True,
                              show_progress_bar=False)
        return np.asarray(q, dtype=np.float32)[0]

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        if not self.chunks:
            return []
        top_k = max(1, min(top_k, len(self.chunks)))
        if self.use_dense and self.embeddings is not None:
            q = self.encode_query(query)
            if self.faiss_index is not None:
                sims, idx = self.faiss_index.search(q[None, :], top_k)
                return [(self.chunks[int(i)], float(s)) for s, i in zip(sims[0], idx[0]) if i >= 0]
            sims = self.embeddings @ q
            order = np.argsort(-sims, kind="stable")[:top_k]
            return [(self.chunks[int(i)], float(sims[i])) for i in order]
        return self.bm25.search(query, top_k) if self.bm25 else []

    def search_bm25(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        return self.bm25.search(query, top_k) if self.bm25 else []

    def search_dense(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """Dense-only search; returns [] if the dense backend is unavailable."""
        if not (self.use_dense and self.embeddings is not None):
            return []
        return self.search(query, top_k)
