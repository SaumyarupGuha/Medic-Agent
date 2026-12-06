"""Ingestion, BM25, dense/FAISS (stub embedder), RRF fusion, reranker, retrieval metrics."""

import hashlib
import os

import numpy as np
import pytest

import metrics as M
from ingestion import DocumentChunker, KnowledgeIngestionPipeline
from retrieval import CrossEncoderReranker, build_retriever, collapse_to_docs, reciprocal_rank_fusion
from vector_store import BM25Index, VectorStoreIndex, tokenize


GUIDELINES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "guidelines")


@pytest.fixture(scope="module")
def chunks():
    """Retrieval LOGIC is tested on a fixed fixture corpus (the paraphrased 43-guideline knowledge base), so these
    tests do not silently change meaning when the production corpus is replaced."""
    return KnowledgeIngestionPipeline(os.path.join(GUIDELINES, "clinical_knowledge_base_v2_176.json")).load_and_chunk_all()


@pytest.fixture(scope="module")
def prod_chunks():
    """The production corpus the pipeline loads by default (authentic guideline text)."""
    return KnowledgeIngestionPipeline().load_and_chunk_all()


class StubEmbedder:
    """Deterministic 64-d bag-of-hashed-words embedder (no model download)."""
    def __init__(self):
        self.encode_calls = 0

    def encode(self, texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False):
        self.encode_calls += 1
        out = []
        for t in texts:
            v = np.zeros(64, dtype=np.float32)
            for w in tokenize(t):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            n = np.linalg.norm(v)
            out.append(v / (n or 1.0))
        return np.array(out)


# ---- ingestion ---------------------------------------------------------------------------------
def test_production_corpus_shape(prod_chunks):
    assert len({c["doc_id"] for c in prod_chunks}) == 33 and len(prod_chunks) == 2234
    assert len({c["chunk_id"] for c in prod_chunks}) == len(prod_chunks)                 # chunk ids are unique
    assert all(c["text"] and c["source_url"].startswith("https://") and c["source_file_sha256"] for c in prod_chunks)


def test_fixture_corpus_shape(chunks):
    assert len({c["doc_id"] for c in chunks}) == 43 and len(chunks) >= 150
    assert {"Summary", "Recommendations", "Dosing", "Safety and monitoring"} <= {c["section"] for c in chunks}
    assert all(c["chunk_id"] and c["url"] and c["text"] for c in chunks)


def test_sliding_window_splits_long_text_with_overlap():
    words = " ".join(f"w{i}" for i in range(100))
    out = DocumentChunker(chunk_size=40, chunk_overlap=10).chunk_text(words, {"id": "X"})
    assert len(out) == 3 and all(c["token_count"] <= 40 for c in out)      # windows start at words 0, 30, 60
    assert out[0]["text"].split()[-10:] == out[1]["text"].split()[:10]       # overlap is real
    assert out[-1]["text"].split()[-1] == "w99"                              # nothing is lost at the end


def test_chunker_validates_arguments():
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=10, chunk_overlap=10)


def test_short_text_is_one_chunk():
    assert len(DocumentChunker().chunk_text("a short summary", {"id": "X"})) == 1


# ---- BM25 --------------------------------------------------------------------------------------
def test_bm25_finds_relevant_guideline(chunks):
    top = BM25Index(chunks).search("sublingual nitroglycerin angina sildenafil", 3)
    assert "AHA-CAD-04" in [c["doc_id"] for c, _ in top]


def test_bm25_empty_query_is_safe(chunks):
    assert BM25Index(chunks).search("", 3)[0][1] == 0.0


# ---- dense / FAISS --------------------------------------------------------------------------------
def test_dense_uses_faiss_and_matches_numpy(chunks, tmp_path):
    faiss_store = VectorStoreIndex(chunks, cache_dir=str(tmp_path / "a"), embedder=StubEmbedder(), model_name="stub", use_faiss=True)
    numpy_store = VectorStoreIndex(chunks, cache_dir=str(tmp_path / "b"), embedder=StubEmbedder(), model_name="stub", use_faiss=False)
    assert numpy_store.backend == "dense-numpy"
    try:
        import faiss  # noqa: F401
        assert faiss_store.backend == "dense-faiss-ip"
    except ImportError:
        pytest.skip("faiss not installed")
    q = "sublingual nitroglycerin for angina"
    a = faiss_store.search(q, 5)
    b = numpy_store.search(q, 5)
    # same scores in the same order (FAISS and numpy may break exact ties between different chunks differently)
    assert [round(s, 4) for _, s in a] == [round(s, 4) for _, s in b]
    assert a[0][0]["chunk_id"] == b[0][0]["chunk_id"]


def test_embedding_cache_reused_and_invalidated(chunks, tmp_path):
    e1 = StubEmbedder()
    VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=e1, model_name="stub")
    assert e1.encode_calls == 1
    e2 = StubEmbedder()
    s = VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=e2, model_name="stub")
    assert e2.encode_calls == 0 and s.embeddings.shape[0] == len(chunks)          # cache hit
    e3 = StubEmbedder()
    VectorStoreIndex(chunks[:-1], cache_dir=str(tmp_path), embedder=e3, model_name="stub")
    assert e3.encode_calls == 1                                                    # content changed -> re-encode


def test_offline_falls_back_to_bm25(chunks, tmp_path):
    s = VectorStoreIndex(chunks, cache_dir=str(tmp_path))          # RAG_OFFLINE=1 (conftest)
    assert s.backend == "bm25" and not s.use_dense
    assert s.search("hypertension", 3)


# ---- fusion / strategies / reranking -----------------------------------------------------------------
def test_rrf_prefers_items_ranked_by_both(chunks):
    a = [(chunks[0], 1.0), (chunks[1], 0.9), (chunks[2], 0.8)]
    b = [(chunks[2], 5.0), (chunks[0], 4.0), (chunks[3], 3.0)]
    fused = reciprocal_rank_fusion([a, b])
    assert [c["chunk_id"] for c, _ in fused[:2]] == [chunks[0]["chunk_id"], chunks[2]["chunk_id"]]


def test_collapse_to_docs_keeps_best_chunk_per_guideline(chunks):
    same_doc = [c for c in chunks if c["doc_id"] == chunks[0]["doc_id"]]
    res = [(same_doc[0], 3.0), (same_doc[1], 2.0), (chunks[-1], 1.0)]
    out = collapse_to_docs(res)
    assert len(out) == 2 and out[0][0]["chunk_id"] == same_doc[0]["chunk_id"]


def test_retriever_strategy_names_and_explicit_degradation(chunks, tmp_path):
    dense = VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=StubEmbedder(), model_name="stub")
    assert build_retriever(dense, "auto").name == "dense"          # best on dev and test
    assert build_retriever(dense, "hybrid").name == "hybrid"
    assert build_retriever(dense, "dense").name == "dense"
    assert build_retriever(dense, "bm25").name == "bm25"
    offline = VectorStoreIndex(chunks, cache_dir=str(tmp_path / "o"))
    r = build_retriever(offline, "hybrid")
    assert r.requested == "hybrid" and r.name == "bm25"                 # degradation is visible, not silent


def test_search_docs_returns_distinct_guidelines(chunks, tmp_path):
    dense = VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=StubEmbedder(), model_name="stub")
    docs = [c["doc_id"] for c, _ in build_retriever(dense, "hybrid").search_docs("hypertension blood pressure", 5)]
    assert len(docs) == len(set(docs)) == 5


class StubCrossEncoder:
    def predict(self, pairs):
        return np.array([float("nitroglycerin" in p[1].lower()) for p in pairs])


def test_reranker_reorders_and_noop_when_unavailable(chunks):
    cands = [(chunks[0], 1.0), (next(c for c in chunks if c["doc_id"] == "AHA-CAD-04"), 0.5)]
    out = CrossEncoderReranker(model=StubCrossEncoder()).rerank("angina", cands, 2)
    assert out[0][0]["doc_id"] == "AHA-CAD-04"
    noop = CrossEncoderReranker(model=None)
    assert not noop.available and [c["chunk_id"] for c, _ in noop.rerank("q", cands, 2)] == [c["chunk_id"] for c, _ in cands]


# ---- metrics ----------------------------------------------------------------------------------------
def test_ranking_metrics():
    ranks = [1, 2, None, 5]
    assert M.hit_at_k(ranks, 1) == 0.25 and M.hit_at_k(ranks, 5) == 0.75
    assert M.mrr(ranks) == pytest.approx((1 + 0.5 + 0 + 0.2) / 4)
    assert M.ndcg_at_k([1], 10) == 1.0 and M.ndcg_at_k([None], 10) == 0.0


def test_wilson_interval_behaves_at_the_extremes():
    lo, hi = M.wilson_ci(100, 100)
    assert 0.96 < lo < 1.0 and hi == pytest.approx(1.0)      # 100/100 is NOT "100% certain"
    assert M.wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = M.wilson_ci(50, 100)
    assert lo < 0.5 < hi


def test_confusion_summary_rates():
    cm = {"A": {"A": 8, "C": 1, "B": 1}, "C": {"A": 2, "C": 7, "B": 1}, "B": {"A": 1, "C": 1, "B": 8}}
    s = M.confusion_summary(cm)
    assert s["overall_accuracy_pct"] == pytest.approx(76.67, abs=0.01)
    assert s["lethal_breach_rate_pct"] == 20.0 and s["safe_false_block_rate_pct"] == 10.0


# ---- multi-query decomposition + coverage follow-up --------------------------------------------------
def test_build_subqueries_one_per_entity():
    from query_planning import build_subqueries, entities_for_coverage
    profile = {"conditions": ["COPD"], "current_medications": ["Tiotropium 18mcg"]}
    qs = build_subqueries("breathless patient", profile)
    assert qs[0] == "breathless patient"
    assert any("COPD" in q for q in qs) and any("Tiotropium" in q for q in qs)
    assert entities_for_coverage(profile) == ["COPD", "Tiotropium"]


def test_build_subqueries_bounded_and_deduplicated():
    from query_planning import build_subqueries
    profile = {"conditions": [f"condition{i}" for i in range(10)]}
    qs = build_subqueries("q", profile, max_subqueries=4)
    assert len(qs) == 4
    dup_profile = {"conditions": ["Hypertension", "hypertension"]}   # case-insensitive de-dup
    assert len(build_subqueries("q", dup_profile)) == 2


def test_build_subqueries_falls_back_to_single_query_with_no_profile():
    from query_planning import build_subqueries
    assert build_subqueries("plain query", {}) == ["plain query"]
    assert build_subqueries("plain query", None) == ["plain query"]


def test_search_multi_fuses_all_subqueries(chunks, tmp_path):
    dense = VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=StubEmbedder(), model_name="stub")
    r = build_retriever(dense, "bm25")
    results, info = r.search_multi(["hypertension treatment", "nitroglycerin sildenafil interaction"], top_k=6)
    assert info["subqueries"] == ["hypertension treatment", "nitroglycerin sildenafil interaction"]
    docs = {c["doc_id"] for c, _ in results}
    assert "NICE-HTN-01" in docs or "AHA-CAD-04" in docs   # at least one topic surfaced


def test_search_multi_followup_covers_a_missed_entity(chunks, tmp_path):
    dense = VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=StubEmbedder(), model_name="stub")
    r = build_retriever(dense, "bm25")
    # a query that has nothing to do with gout, but the patient profile names it as an entity to cover
    results, info = r.search_multi(["unrelated headache query"], top_k=3, coverage_entities=["gout"], max_followups=1)
    assert "gout" in [e.lower() for e in info["uncovered_entities"]] or info["followup_queries"] == ["gout clinical guideline"]
    if info["followup_queries"]:
        assert any("gout" in c["text"].lower() or "gout" in c["title"].lower() for c, _ in results)


def test_search_multi_respects_max_followups(chunks, tmp_path):
    dense = VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=StubEmbedder(), model_name="stub")
    r = build_retriever(dense, "bm25")
    _, info = r.search_multi(["q"], top_k=3, coverage_entities=["a", "b", "c", "d"], max_followups=2)
    assert len(info["followup_queries"]) <= 2


def test_search_multi_empty_subqueries_returns_empty(chunks, tmp_path):
    dense = VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=StubEmbedder(), model_name="stub")
    r = build_retriever(dense, "bm25")
    results, info = r.search_multi([], top_k=3)
    assert results == [] and info["subqueries"] == []


def test_search_docs_multi_collapses_to_distinct_guidelines(chunks, tmp_path):
    dense = VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=StubEmbedder(), model_name="stub")
    r = build_retriever(dense, "hybrid")
    docs, info = r.search_docs_multi(["hypertension", "diabetes"], top_k=5)
    ids = [c["doc_id"] for c in [d[0] for d in docs]] if False else [c["doc_id"] for c, _ in docs]
    assert len(ids) == len(set(ids)) == 5


def test_pipeline_uses_single_query_when_profile_has_no_entities(tmp_path):
    from rag_pipeline import MedicalRAGCSVEPipeline
    p = MedicalRAGCSVEPipeline(use_llm=False, cache_dir=str(tmp_path))
    r = p.run_query("hypertension first-line therapy", {"age": 50}, "draft", top_k=3)
    assert r["retrieval_info"]["subqueries"] == ["hypertension first-line therapy"]


def test_pipeline_decomposes_multi_condition_query(tmp_path):
    from rag_pipeline import MedicalRAGCSVEPipeline
    p = MedicalRAGCSVEPipeline(use_llm=False, cache_dir=str(tmp_path))
    prof = {"conditions": ["Acute Gout Flare"], "current_medications": ["Colchicine 0.5mg"]}
    r = p.run_query("joint pain", prof, "draft", top_k=5)
    assert len(r["retrieval_info"]["subqueries"]) > 1
    assert r["retrieved_chunks"]   # still returns results, no crash


# ---- real fetched excerpts (kb_real_text_batch1) -----------------------------------------------------
def test_fetched_real_chunks_are_tagged_and_isolated(chunks):
    fetched = [c for c in chunks if c["text_source"] == "fetched-real"]
    assert len(fetched) == 4   # one excerpt each for CDC-OPIOID-30, NICE-HTN-01, ADA-DM2-03, WHO-TB-18
    for c in fetched:
        assert c["source_name"] and c["source_url"].startswith("https://") and c["fetch_date"]
        assert c["section"] == "Primary Source Excerpt (fetched)"
    # the paraphrased Summary/section chunks of THOSE SAME documents must stay tagged 'paraphrased'
    same_docs = {c["doc_id"] for c in fetched}
    other_chunks = [c for c in chunks if c["doc_id"] in same_docs and c["text_source"] != "fetched-real"]
    assert other_chunks and all(c["text_source"] == "paraphrased" for c in other_chunks)


def test_all_other_chunks_default_to_paraphrased(chunks):
    assert all(c["text_source"] in ("paraphrased", "fetched-real") for c in chunks)
    assert sum(c["text_source"] == "paraphrased" for c in chunks) == len(chunks) - 4


# ---- rerank pool is bounded regardless of the caller's requested top_k (perf regression guard) ------------------
def test_rerank_pool_bounded_regardless_of_requested_top_k(chunks, tmp_path):
    """search_docs over-fetches a large candidate pool for doc-diversity; that must never make the cross-encoder
    rerank the whole over-fetch depth (this made hybrid+rerank ~5x slower than intended - see retrieval.py)."""
    calls = {"n": 0, "max_pool": 0}
    real_predict = None

    class CountingCrossEncoder:
        def predict(self, pairs):
            calls["n"] += 1
            calls["max_pool"] = max(calls["max_pool"], len(pairs))
            return [1.0 - i * 0.01 for i in range(len(pairs))]

    dense = VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=StubEmbedder(), model_name="stub")
    reranker = CrossEncoderReranker(model=CountingCrossEncoder())
    r = build_retriever(dense, "hybrid+rerank", reranker=reranker)
    docs = r.search_docs("hypertension treatment guideline", top_k=10)   # search_docs over-fetches to ~60 internally
    assert len(docs) == 10 and len({c["doc_id"] for c, _ in docs}) == 10
    assert calls["max_pool"] <= r.rerank_depth, f"reranked {calls['max_pool']} candidates, expected <= {r.rerank_depth}"


def test_search_hybrid_rerank_respects_small_top_k(chunks, tmp_path):
    dense = VectorStoreIndex(chunks, cache_dir=str(tmp_path), embedder=StubEmbedder(), model_name="stub")
    r = build_retriever(dense, "hybrid+rerank")
    results = r.search("hypertension", top_k=3)
    assert len(results) == 3
