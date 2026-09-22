"""Multi-relevant retrieval scoring: the audited relevance map and its use in the evaluator."""

import json
import os

import pytest

import metrics as M
from evaluator import BenchmarkEvaluator

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEVANCE_PATH = os.path.join(CODE, "data", "benchmark", "retrieval_relevance.json")


def test_first_hit_rank_multi():
    docs = ["A", "B", "C", "D"]
    assert M.first_hit_rank_multi(docs, {"C"}) == 3
    assert M.first_hit_rank_multi(docs, {"X", "B"}) == 2       # first of several acceptable targets
    assert M.first_hit_rank_multi(docs, {"Z"}) is None
    assert M.first_hit_rank_multi(docs, set()) is None
    assert M.first_hit_rank_multi([], {"A"}) is None


def test_relevance_file_exists_and_is_well_formed():
    assert os.path.exists(RELEVANCE_PATH), "run scripts/audit_retrieval_targets.py"
    data = json.load(open(RELEVANCE_PATH, encoding="utf-8"))
    assert data["n_scenarios"] == 300
    for sid, v in data["scenarios"].items():
        assert set(v) >= {"primary", "primary_relatedness", "primary_looks_mismatched", "additional_relevant"}
        assert isinstance(v["additional_relevant"], list)
        # the primary is NEVER altered by the audit (only additions/flags are produced)
        assert v["primary"] not in v["additional_relevant"]


def test_evaluator_reports_multi_relevant_alongside_single_label(tmp_path):
    ev = BenchmarkEvaluator(split="dev", results_dir=str(tmp_path), retrieval_strategy="bm25")
    ev.benchmark_data = ev.benchmark_data[:30]
    res = ev.evaluate_retrieval()
    assert res["has_multi_relevant_labels"] is True
    row = res["table"]["bm25"]
    assert "multi_relevant" in row
    # multi-relevant Hit@k can only be >= single-label Hit@k (accepting more targets never hurts)
    for k in (1, 3, 5, 10):
        assert row["multi_relevant"][f"hit@{k}"] >= row[f"hit@{k}"]


def test_accepted_targets_falls_back_to_primary_only_without_the_file(tmp_path, monkeypatch):
    ev = BenchmarkEvaluator(split="dev", results_dir=str(tmp_path), retrieval_strategy="bm25")
    monkeypatch.setattr(ev, "_relmap_cache", {}, raising=False)   # simulate the audit file being absent
    sc = next(s for s in ev.benchmark_data)
    from evaluator import target_guideline
    assert ev._accepted_targets(sc) == ({target_guideline(sc)} if target_guideline(sc) else set())
