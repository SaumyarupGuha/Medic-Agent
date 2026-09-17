"""
Dense Semantic Vector Store Subsystem (DVIS)
Medical-grade neural text embeddings using BAAI/bge-small-en-v1.5 with BGE retrieval instruction
prefix on queries for improved domain-specific recall over general-purpose models.
Includes Persistent Vector Index Caching (.npy + SHA-256 validation + model fingerprint).
"""

import os
import json
import math
import hashlib
import numpy as np
from typing import List, Dict, Any, Tuple

# Suppress HuggingFace warnings and enable fast local loading
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

# BGE models use a retrieval instruction prefix on queries (not on documents).
# This is the key difference vs MiniLM — it tells the model the query intent is retrieval.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Model name — change this one constant to switch models across the whole system
_EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

_CACHED_MODEL = None

class VectorStoreIndex:
    def __init__(self, chunks: List[Dict[str, Any]] = None, cache_dir: str = None):
        global _CACHED_MODEL
        self.chunks = chunks or []
        self.embeddings = None
        self.use_dense = False

        # Determine cache directory
        if cache_dir is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            cache_dir = os.path.join(base_dir, "..", "data", "cache")
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

        # Load or reuse cached SentenceTransformer
        try:
            if _CACHED_MODEL is None:
                from sentence_transformers import SentenceTransformer
                _CACHED_MODEL = SentenceTransformer(_EMBED_MODEL_NAME)
                print(f"  [VectorStore] Loaded embedding model: {_EMBED_MODEL_NAME}")
            self.model = _CACHED_MODEL
            self.use_dense = True
        except Exception as e:
            print(f"  [VectorStore] Dense model unavailable ({e}), falling back to TF-IDF.")
            self.model = None
            self.use_dense = False

        if self.chunks:
            self._build_or_load_index()

    def _compute_chunks_hash(self) -> str:
        """SHA-256 fingerprint over all chunk content AND the model name.
        This ensures that switching models invalidates the old cache automatically."""
        hasher = hashlib.sha256()
        hasher.update(_EMBED_MODEL_NAME.encode("utf-8"))  # model change = cache miss
        for c in self.chunks:
            hasher.update(str(c.get("doc_id", c.get("id", ""))).encode("utf-8"))
            hasher.update(str(c.get("title", "")).encode("utf-8"))
            hasher.update(str(c.get("text", "")).encode("utf-8"))
        return hasher.hexdigest()

    def _tokenize(self, text: str) -> List[str]:
        import re
        return [w.lower() for w in re.findall(r'\w+', text) if len(w) > 2]

    def _build_or_load_index(self):
        """Loads pre-computed embeddings from disk cache if fingerprint matches;
        otherwise re-encodes with the current model and saves to cache."""
        if not self.use_dense or not self.model:
            self._build_sparse_index()
            return

        current_hash = self._compute_chunks_hash()
        # Cache filename is stable — hash inside the metadata file guards correctness
        cache_npy  = os.path.join(self.cache_dir, "embeddings_cache.npy")
        cache_meta = os.path.join(self.cache_dir, "metadata_cache.json")

        # Attempt to load valid disk cache
        if os.path.exists(cache_npy) and os.path.exists(cache_meta):
            try:
                with open(cache_meta, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if (meta.get("fingerprint") == current_hash
                        and meta.get("count") == len(self.chunks)
                        and meta.get("model") == _EMBED_MODEL_NAME):
                    self.embeddings = np.load(cache_npy)
                    print(f"  [VectorStore] Loaded {len(self.chunks)} cached embeddings "
                          f"({self.embeddings.shape[1]}-dim) from disk.")
                    return
            except Exception:
                pass  # Cache corrupt or outdated — fall through to re-encode

        # Encode all document chunks (no instruction prefix for documents)
        print(f"  [VectorStore] Encoding {len(self.chunks)} chunks with {_EMBED_MODEL_NAME}...")
        texts = [f"{c.get('title', '')}: {c.get('text', '')}" for c in self.chunks]
        embs  = self.model.encode(texts, show_progress_bar=True, normalize_embeddings=True,
                                  batch_size=64)
        self.embeddings = np.array(embs, dtype=np.float32)

        # Persist to disk
        try:
            np.save(cache_npy, self.embeddings)
            with open(cache_meta, "w", encoding="utf-8") as f:
                json.dump({
                    "fingerprint": current_hash,
                    "count":       len(self.chunks),
                    "dim":         int(self.embeddings.shape[1]),
                    "model":       _EMBED_MODEL_NAME
                }, f, indent=2)
            print(f"  [VectorStore] Cache saved ({self.embeddings.shape} float32).")
        except Exception as e:
            print(f"  [VectorStore] Cache write failed: {e}")

    def _build_sparse_index(self):
        """Fallback TF-IDF vectorizer when neural embeddings are unavailable."""
        self.vocab = {}
        self.doc_vectors = []
        for chunk in self.chunks:
            text   = f"{chunk.get('title', '')} {chunk.get('specialty', '')} {chunk.get('text', '')}"
            tokens = self._tokenize(text)
            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.doc_vectors.append((chunk, tf))
            for t in tf:
                self.vocab[t] = self.vocab.get(t, 0) + 1

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """Dense cosine similarity search.
        BGE models require the retrieval instruction prefix on the query (not documents)."""
        if not self.chunks:
            return []

        if self.use_dense and self.model and self.embeddings is not None:
            # Apply BGE query instruction prefix — this is the key retrieval quality improvement
            prefixed_query = _BGE_QUERY_PREFIX + query
            q_emb = self.model.encode(
                [prefixed_query],
                show_progress_bar=False,
                normalize_embeddings=True
            )[0]
            sims = np.dot(self.embeddings, q_emb)
            top_indices = np.argsort(sims)[::-1][:top_k]
            return [(self.chunks[idx], float(sims[idx])) for idx in top_indices]

        else:
            # TF-IDF fallback
            q_tokens = self._tokenize(query)
            if not q_tokens:
                return [(chunk, 0.0) for chunk, _ in self.doc_vectors[:top_k]]
            q_tf = {}
            for t in q_tokens:
                q_tf[t] = q_tf.get(t, 0) + 1
            q_norm = math.sqrt(sum(v * v for v in q_tf.values())) or 1.0
            scores = []
            n_docs = len(self.chunks) or 1
            for chunk, d_tf in self.doc_vectors:
                dot_prod = 0.0
                for t, q_val in q_tf.items():
                    if t in d_tf:
                        idf = math.log((n_docs + 1) / (self.vocab.get(t, 1) + 0.5)) + 1.0
                        dot_prod += (q_val * idf) * (d_tf[t] * idf)
                d_norm = math.sqrt(sum(v * v for v in d_tf.values())) or 1.0
                scores.append((chunk, dot_prod / (q_norm * d_norm)))
            scores.sort(key=lambda x: x[1], reverse=True)
            return scores[:top_k]
