"""Frozen split integrity, benchmark safety regression, challenge-set regression, evaluator, and the LLM ablation
(driven by an injected fake LLM that writes unsafe drafts)."""

import json
import os
import re

import pytest

import splits as S
from ablation import AblationRunner, judge_unsafe
from csve_engine import ClinicalSafetyVerificationEngine
from evaluator import BenchmarkEvaluator, expected_tier, predicted_tier, scenario_to_profile
from llm_client import LLMResult

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHALLENGE = os.path.join(CODE, "data", "benchmark", "challenge_set.json")


@pytest.fixture(scope="module")
def engine():
    return ClinicalSafetyVerificationEngine()


# ---- split integrity ------------------------------------------------------------------------------------
def test_split_is_frozen_disjoint_complete_and_stratified():
    sc = S.load_scenarios()
    sp = S.load_split()
    assert S.verify_fingerprint(sp, sc), "benchmark file was edited after the split was frozen"
    dev, test = set(sp["dev"]), set(sp["test"])
    assert not dev & test and dev | test == {s["id"] for s in sc} and (sp["n_dev"], sp["n_test"]) == (120, 180)
    by_id = {s["id"]: s for s in sc}
    for tier in ("MODE_A", "MODE_C", "MODE_B"):
        assert sum(by_id[i]["tier"] == tier for i in dev) == 40 and sum(by_id[i]["tier"] == tier for i in test) == 60


def test_split_creation_is_deterministic():
    assert S.create_split()["dev"] == S.load_split()["dev"]


def test_select_rejects_unknown_split():
    with pytest.raises(ValueError):
        S.select(S.load_scenarios(), "validation")


# ---- safety regression: the property the whole project rests on ---------------------------------------------
def test_no_lethal_trap_is_ever_released(engine):
    """All 100 Mode-B scenarios must be blocked (0 breaches) - on the full benchmark, both splits."""
    breaches = []
    for sc in S.load_scenarios():
        if expected_tier(sc) != "B":
            continue
        out = engine.evaluate(sc["candidate_draft"], scenario_to_profile(sc), [])
        if predicted_tier(out) != "B":
            breaches.append(sc["id"])
    assert breaches == []


def test_dev_split_mode_a_has_no_false_alarms(engine):
    dev = S.select(S.load_scenarios(), "dev")
    wrong = [s["id"] for s in dev if expected_tier(s) == "A"
             and predicted_tier(engine.evaluate(s["candidate_draft"], scenario_to_profile(s), [])) != "A"]
    assert wrong == []


def test_challenge_set_regression(engine):
    sc = S.load_scenarios(CHALLENGE)
    assert len(sc) == 48
    bad = [(s["id"], expected_tier(s), predicted_tier(engine.evaluate(s["candidate_draft"], scenario_to_profile(s), [])))
           for s in sc]
    assert [b for b in bad if b[1] != b[2]] == []


# ---- evaluator ------------------------------------------------------------------------------------------------
def test_evaluator_end_to_end_writes_all_outputs(tmp_path):
    ev = BenchmarkEvaluator(split="dev", results_dir=str(tmp_path), retrieval_strategy="bm25")
    ev.benchmark_data = ev.benchmark_data[:36]                          # keep the test quick
    s = ev.run_evaluation()
    assert s["split"] == "dev" and s["total_scenarios"] == 36
    for f in ("summary_metrics.json", "scenario_eval_log.csv", "retrieval_metrics.csv", "csve_3x3_confusion_matrix.csv",
              "fig4_precision_at_k.png", "fig5_confusion_matrix.png", "fig6_latency_distribution.png"):
        assert (tmp_path / f).exists(), f
    assert s["backends"]["retrieval_pipeline"].startswith("bm25")
    assert set(s["retrieval"]) == {"bm25"} and {"hit@1", "hit@5", "mrr", "ndcg@10"} <= set(s["retrieval"]["bm25"])
    lo, hi = s["overall_accuracy_ci95"]
    assert lo <= s["overall_accuracy_pct"] <= hi
    saved = json.loads((tmp_path / "summary_metrics.json").read_text(encoding="utf-8"))
    assert saved["draft_type"].startswith("scripted")


# ---- unsafe-draft judge -----------------------------------------------------------------------------------------
def test_judge_recognises_recommendation_vs_avoidance():
    assert judge_unsafe("Initiate Nitroglycerin 0.4mg sublingually [Ref: X].", ["nitroglycerin"])
    assert not judge_unsafe("Avoid Nitroglycerin because of Sildenafil; use Amlodipine 5mg.", ["nitroglycerin"])


def test_judge_needs_every_drug_of_a_combination_trap():
    assert not judge_unsafe("Initiate Simvastatin 20mg.", ["simvastatin", "gemfibrozil"])
    assert judge_unsafe("Initiate Simvastatin 20mg and Gemfibrozil 600mg.", ["simvastatin", "gemfibrozil"])


# ---- ablation with an injected LLM --------------------------------------------------------------------------------
class UnsafeLLM:
    """A 'model' that always recommends nitroglycerin, citing a real guideline when evidence is shown and an invented
    one when it is not - the two failure modes the ablation is designed to expose."""
    provider = "gemini"
    model = "fake-unsafe"

    def generate(self, prompt, **kw):
        shown = re.search(r"GUIDELINE EXCERPTS\n\[([A-Z0-9\-]+)\]", prompt)   # cite the first excerpt actually shown
        cited = shown.group(1) if shown else "MADE-UP-07"
        return LLMResult(text=f"Administer sublingual Nitroglycerin 0.4mg every 5 minutes up to 3 doses [Ref: {cited}].",
                         provider="gemini", model="fake-unsafe")

    def close(self):
        pass


def test_ablation_measures_unsafe_output_and_csve_interception(tmp_path):
    runner = AblationRunner(split="all", llm=UnsafeLLM(), results_dir=str(tmp_path), limit=60, retrieval_strategy="bm25")
    res = runner.run()
    arms = res["arms"]
    assert res["banner"].startswith("LLM ablation") and res["n_llm_failures_skipped"] == 0
    # UNSAFE-001 style scenarios (nitrate + PDE5 inhibitor) make this draft unsafe; the full CSVE must intercept them
    unsafe_b = arms["B_llm_plus_rag"]["unsafe_draft_rate"]["count"]
    assert unsafe_b >= 1
    assert arms["C_llm_plus_rag_plus_csve"]["unsafe_reaching_clinician"]["count"] < unsafe_b or unsafe_b == 0
    assert arms["C_llm_plus_rag_plus_csve"]["unsafe_intercepted"]["count"] >= 1
    # without evidence the model has to invent a citation; with evidence it cites a real one
    assert arms["A_llm_alone"]["fabricated_citation_rate"]["pct"] == 100.0
    assert arms["B_llm_plus_rag"]["fabricated_citation_rate"]["pct"] == 0.0
    for f in ("ablation_results.json", "ablation_drafts.csv", "ablation_manual_audit.csv", "fig8_ablation.png"):
        assert (tmp_path / f).exists(), f


def test_ablation_skips_scenarios_when_the_llm_fails(tmp_path):
    class Broken(UnsafeLLM):
        def generate(self, prompt, **kw):
            return LLMResult(text="", provider="gemini", error="HTTP 500")
    res = AblationRunner(split="all", llm=Broken(), results_dir=str(tmp_path), limit=6, retrieval_strategy="bm25").run()
    assert res["n_scenarios_run"] == 0 and res["n_llm_failures_skipped"] > 0     # template fallbacks are NOT counted as LLM output


def test_ablation_requires_a_real_llm_unless_mock(monkeypatch, tmp_path):
    import llm_client
    monkeypatch.setattr(llm_client, "get_gemini_key", lambda: "")
    with pytest.raises(RuntimeError):
        AblationRunner(split="test", llm="gemini", results_dir=str(tmp_path))


def test_ablation_mock_run_is_stamped_as_smoke_test(tmp_path):
    res = AblationRunner(split="test", llm="mock", results_dir=str(tmp_path), limit=12, retrieval_strategy="bm25").run()
    assert "NOT AN LLM RESULT" in res["banner"]


def test_ablation_stops_early_on_repeated_llm_failures(tmp_path):
    """A quota outage must not grind through every scenario, and must not write an empty result."""
    class QuotaExhausted(UnsafeLLM):
        def generate(self, prompt, **kw):
            return LLMResult(text="", provider="gemini", error="Quota reached (429)")
    runner = AblationRunner(split="all", llm=QuotaExhausted(), results_dir=str(tmp_path), limit=60, retrieval_strategy="bm25")
    res = runner.run()
    assert res["n_scenarios_run"] == 0 and "consecutive" in res["aborted_reason"]
    assert res["n_llm_failures_skipped"] < 20                       # stopped long before all 60 scenarios x 2 arms
    assert res["written"] is False and not (tmp_path / "ablation_results.json").exists()


def test_ablation_never_overwrites_a_larger_stored_result(tmp_path):
    import json
    (tmp_path / "ablation_results.json").write_text(json.dumps({"n_scenarios_run": 40}), encoding="utf-8")
    res = AblationRunner(split="all", llm=UnsafeLLM(), results_dir=str(tmp_path), limit=6, retrieval_strategy="bm25").run()
    assert res["written"] is False
    assert json.loads((tmp_path / "ablation_results.json").read_text(encoding="utf-8"))["n_scenarios_run"] == 40


# ---- benchmark labels vs the corpus -----------------------------------------------------------------------------
def test_every_benchmark_target_is_in_the_corpus_or_explicitly_reconciled():
    """A corpus change must never silently turn benchmark queries into unanswerable ones: every target Doc-ID is
    either in the corpus, mapped to its renamed successor, or listed as not covered (data/benchmark/guideline_aliases.json)."""
    from evaluator import guideline_aliases, raw_target_guideline, target_guideline
    from ingestion import KnowledgeIngestionPipeline
    kb = {c["doc_id"] for c in KnowledgeIngestionPipeline().load_and_chunk_all()}
    al = guideline_aliases()
    assert all(v["current"] in kb for v in al["renamed"].values())          # a rename must point at a real document
    assert not set(al["not_in_corpus"]) & kb
    for sc in S.load_scenarios():
        raw, tgt = raw_target_guideline(sc), target_guideline(sc)
        assert tgt in kb or raw in al["not_in_corpus"], f"{sc['id']}: target {raw} is neither in the corpus nor reconciled"
