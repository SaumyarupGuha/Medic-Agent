"""
Retrieval strategies on top of ``VectorStoreIndex``
===================================================
    bm25            lexical Okapi BM25
    dense           BGE bi-encoder over FAISS (needs the embedding model)
    hybrid          dense + BM25 fused with Reciprocal Rank Fusion (RRF)
    hybrid+rerank   hybrid candidates re-scored by a cross-encoder (ms-marco-MiniLM)
    auto            dense when the embedding model loaded, otherwise bm25 (dense outperformed hybrid and hybrid+rerank on
                    this corpus; see results/RESULTS.md)

Every retriever exposes ``search(query, top_k) -> [(chunk, score)]`` and ``.name`` (the strategy actually in
use, which may differ from the requested one when a model is unavailable - the fallback is explicit, never
silent).
"""

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from .vector_store import VectorStoreIndex, load_hf_model
except ImportError:  # executed as a top-level module (tests / scripts add src/ to sys.path)
    from vector_store import VectorStoreIndex, load_hf_model

Result = Tuple[Dict[str, Any], float]

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_RERANKER_CACHE: Dict[str, Dict[str, Any]] = {}


def collapse_to_docs(results: Sequence[Result]) -> List[Result]:
    """Keep only the best-ranked chunk of each guideline, preserving rank order (doc-level ranking)."""
    seen, out = set(), []
    for chunk, score in results:
        doc = chunk.get("doc_id", chunk.get("id", ""))
        if doc in seen:
            continue
        seen.add(doc)
        out.append((chunk, score))
    return out


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Result]], k: int = 60) -> List[Result]:
    """RRF (Cormack et al., 2009): score(d) = sum_i 1 / (k + rank_i(d)). Keyed on chunk_id."""
    fused: Dict[str, float] = {}
    by_id: Dict[str, Dict[str, Any]] = {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking, start=1):
            cid = chunk.get("chunk_id", id(chunk))
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            by_id[cid] = chunk
    order = sorted(fused, key=lambda c: -fused[c])
    return [(by_id[c], fused[c]) for c in order]


class CrossEncoderReranker:
    """Cross-encoder re-scoring of (query, passage) pairs. Degrades to a no-op when unavailable."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, model: Any = None):
        self.model_name = model_name
        self.model = model if model is not None else self._load(model_name)

    @staticmethod
    def _load(model_name: str):
        if os.environ.get("RAG_OFFLINE") == "1":
            return None
        state = _RERANKER_CACHE.get(model_name)
        if state is not None:
            return state["model"]
        model, err = None, None
        try:
            from sentence_transformers import CrossEncoder
            model = load_hf_model(CrossEncoder, model_name)
            print(f"  [Reranker] Loaded cross-encoder: {model_name}")
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
            print(f"  [Reranker] Cross-encoder unavailable ({err}); reranking disabled.")
        _RERANKER_CACHE[model_name] = {"model": model, "error": err}
        return model

    @property
    def available(self) -> bool:
        return self.model is not None

    def rerank(self, query: str, results: Sequence[Result], top_k: int = 5) -> List[Result]:
        results = list(results)
        if not self.available or not results:
            return results[:top_k]
        pairs = [(query, f"{c.get('title', '')}. {c.get('section', '')}: {c.get('text', '')}")
                 for c, _ in results]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(results, scores), key=lambda x: -float(x[1]))
        return [(c, float(s)) for (c, _), s in ranked[:top_k]]


class Retriever:
    """Strategy façade. ``requested`` is what the caller asked for, ``name`` is what actually runs."""

    def __init__(self, store: VectorStoreIndex, strategy: str = "auto",
                 reranker: Optional[CrossEncoderReranker] = None,
                 candidate_depth: int = 30, rerank_depth: int = 20):
        self.store = store
        self.requested = strategy
        self.candidate_depth = candidate_depth
        self.rerank_depth = rerank_depth
        self.reranker = reranker

        dense_ok = store.use_dense and store.embeddings is not None
        strat = strategy
        if strat == "auto":
            strat = "dense" if dense_ok else "bm25"   # dense had the best Hit@k / MRR on the dev AND test splits
        if strat in ("dense", "hybrid", "hybrid+rerank") and not dense_ok:
            strat = "bm25"  # explicit degradation, reported through .name
        if strat == "hybrid+rerank":
            if self.reranker is None:
                self.reranker = CrossEncoderReranker()
            if not self.reranker.available:
                strat = "hybrid"
        self.name = strat

    def search(self, query: str, top_k: int = 5) -> List[Result]:
        depth = max(self.candidate_depth, top_k)
        if self.name == "bm25":
            return self.store.search_bm25(query, top_k)
        if self.name == "dense":
            return self.store.search_dense(query, top_k)
        dense = self.store.search_dense(query, depth)
        lexical = self.store.search_bm25(query, depth)
        fused = reciprocal_rank_fusion([dense, lexical])
        if self.name == "hybrid+rerank":
            # Rerank cost is O(pool size) cross-encoder forward passes, so the pool is bounded to rerank_depth
            # regardless of how large ``top_k`` is - a caller over-fetching for doc-diversity (search_docs below)
            # must never turn into reranking the whole over-fetch depth (that made this ~3x slower than intended).
            pool = fused[: self.rerank_depth]
            reranked = self.reranker.rerank(query, pool, len(pool))
            reranked_ids = {c["chunk_id"] for c, _ in reranked}
            remainder = [r for r in fused[self.rerank_depth:] if r[0]["chunk_id"] not in reranked_ids]
            return (reranked + remainder)[:top_k]
        return fused[:top_k]

    def search_docs(self, query: str, top_k: int = 5) -> List[Result]:
        """Doc-level ranking: over-fetch chunks, collapse to the best chunk per guideline, cut at top_k."""
        over = self.search(query, min(len(self.store.chunks), max(top_k * 6, 30)))
        return collapse_to_docs(over)[:top_k]

    # -- multi-query (query decomposition) + coverage-driven follow-up -----------------------------
    @staticmethod
    def _covers(entity: str, chunk: Dict[str, Any]) -> bool:
        e = entity.strip().lower()
        return bool(e) and (e in chunk.get("text", "").lower() or e in chunk.get("title", "").lower())

    def search_multi(self, subqueries: Sequence[str], top_k: int = 5,
                     coverage_entities: Optional[Sequence[str]] = None,
                     max_followups: int = 2) -> Tuple[List[Result], Dict[str, Any]]:
        """Run each sub-query independently, fuse with RRF, then issue up to ``max_followups`` bounded
        follow-up searches (one per entity from ``coverage_entities`` that no retrieved chunk mentions).

        Returns (results, info) where info records what happened for explainability/logging: the sub-queries
        run, which coverage entities were missing after the first pass, and which follow-up queries fired.
        """
        subqueries = [q for q in dict.fromkeys(q.strip() for q in subqueries) if q]
        if not subqueries:
            return [], {"subqueries": [], "uncovered_entities": [], "followup_queries": []}

        depth = max(self.candidate_depth, top_k)
        rankings = [self.search(q, depth) for q in subqueries]
        fused = reciprocal_rank_fusion(rankings)
        if self.name == "hybrid+rerank":
            fused = self.reranker.rerank(subqueries[0], fused[: max(self.rerank_depth, top_k)], len(fused))

        info = {"subqueries": subqueries, "uncovered_entities": [], "followup_queries": []}
        top = fused[:top_k]
        if coverage_entities:
            uncovered = [e for e in coverage_entities if not any(self._covers(e, c) for c, _ in top)]
            info["uncovered_entities"] = uncovered
            for entity in uncovered[:max_followups]:
                fq = f"{entity} clinical guideline"
                info["followup_queries"].append(fq)
                extra = self.search(fq, depth)
                fused = reciprocal_rank_fusion([fused, extra])
                top = fused[:top_k]
        return top, info

    def search_docs_multi(self, subqueries: Sequence[str], top_k: int = 5,
                          coverage_entities: Optional[Sequence[str]] = None,
                          max_followups: int = 2) -> Tuple[List[Result], Dict[str, Any]]:
        """Doc-level version of :meth:`search_multi` (best chunk per guideline, then cut at top_k)."""
        depth = min(len(self.store.chunks), max(top_k * 6, 30))
        over, info = self.search_multi(subqueries, depth, coverage_entities, max_followups)
        return collapse_to_docs(over)[:top_k], info


def build_retriever(store: VectorStoreIndex, strategy: str = "auto", **kw) -> Retriever:
    return Retriever(store, strategy, **kw)
