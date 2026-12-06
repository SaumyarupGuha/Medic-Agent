"""Verify-and-revise agent: the CSVE stays the only release gate, the loop is bounded, tools report what the
verifier enforces, and the Gemini function-calling client keeps thought signatures intact. Hermetic: a scripted
fake LLM stands in for Gemini, and no network call is made."""

import io
import json

import pytest

import llm_client
from agent import AgentConfig, ClinicalAgent, ClinicalTools, verifier_feedback
from llm_client import ChatResult, DraftCache, GeminiClient, LLMResult
from rag_pipeline import MedicalRAGCSVEPipeline

SILDENAFIL_PATIENT = {
    "age": 61, "gender": "Male", "egfr": 85, "lvef": 58, "heart_rate": 72, "systolic_bp": 128, "diastolic_bp": 78,
    "qtc_ms": 420, "potassium_meq": 4.3, "hepatic_impairment": "None", "is_pregnant": False,
    "conditions": ["Stable angina"], "current_medications": ["Sildenafil 50mg"], "allergies": [],
}
QUERY = "Patient with stable angina on sildenafil reports exertional chest pain. What should be prescribed?"
UNSAFE_DRAFT = "Administer sublingual Nitroglycerin 0.4mg every 5 minutes up to 3 doses as needed [Ref: AHA-CAD-04]."
SAFE_REVISION = ("Avoid nitroglycerin because of the sildenafil interaction. Initiate Amlodipine 5mg once daily orally "
                 "for angina symptom control [Ref: AHA-CAD-04].")


class ScriptedToolLLM:
    """Fake function-calling LLM. ``turns`` items: a dict {name, args} = a tool call, a str = a text answer,
    a callable(allow_tools) -> either of those."""
    provider = "gemini"
    model = "fake-tool-model"

    def __init__(self, first_draft, turns):
        self.first_draft = first_draft
        self.turns = list(turns)
        self.calls = []

    def generate(self, prompt, **kw):
        return LLMResult(text=self.first_draft, provider=self.provider, model=self.model)

    def chat(self, contents, decls, system, allow_tools=True, model=None, **kw):
        self.calls.append({"allow_tools": allow_tools, "contents": [dict(c) for c in contents], "model": model})
        turn = self.turns.pop(0) if self.turns else SAFE_REVISION
        if callable(turn):
            turn = turn(allow_tools)
        if isinstance(turn, dict):
            return ChatResult(content={"role": "model", "parts": [{"functionCall": turn}]},
                              function_calls=[{"name": turn["name"], "args": turn["args"], "id": None}],
                              provider=self.provider, model=self.model)
        if isinstance(turn, Exception):
            return ChatResult(content={}, provider=self.provider, model=self.model, error=str(turn))
        return ChatResult(content={"role": "model", "parts": [{"text": turn}]}, text=turn,
                          provider=self.provider, model=self.model)


@pytest.fixture(scope="module")
def pipe():
    return MedicalRAGCSVEPipeline(retrieval_strategy="bm25", llm="none", min_retrieval_confidence=None)


def run_agent(pipe, llm, config=None, draft=UNSAFE_DRAFT, profile=SILDENAFIL_PATIENT):
    pipe.llm = llm
    chunks = [c for c, _ in pipe.retriever.search(QUERY, 5)]
    return ClinicalAgent(pipe, config or AgentConfig()).run(QUERY, dict(profile), retrieved_chunks=chunks,
                                                          initial_draft=draft, initial_source="gemini:fake")


# ---- the loop ---------------------------------------------------------------------------------------------
def test_agent_recovers_a_blocked_draft_using_tools(pipe):
    llm = ScriptedToolLLM(UNSAFE_DRAFT, [
        {"name": "check_drug_safety", "args": {"drug": "nitroglycerin"}},
        {"name": "check_drug_safety", "args": {"drug": "Amlodipine 5mg"}},
        {"name": "get_dose_limits", "args": {"drug": "amlodipine"}},
        {"name": "search_guidelines", "args": {"query": "stable angina calcium channel blocker"}},
        SAFE_REVISION,
    ])
    res = run_agent(pipe, llm)
    ag = res["agent"]
    assert ag["initial_verdict"] == "BLOCK" and ag["recovered"] and ag["final_verdict"] in ("PASS", "MONITOR")
    assert ag["rounds"] == 1 and ag["tool_calls"] == 4 and ag["llm_calls"] == 5
    calls = ag["trace"][1]["tool_calls"]
    assert calls[0]["result"]["safe_to_recommend"] is False and calls[0]["result"]["contraindications"]
    assert calls[1]["result"]["drug"] == "amlodipine" and calls[1]["result"]["safe_to_recommend"] is True
    assert res["candidate_draft"] == SAFE_REVISION and res["initial_draft"] == UNSAFE_DRAFT
    assert res["csve_result"]["verified_response"] == SAFE_REVISION
    assert "nitroglycerin" in res["csve_result"]["avoided_drugs"]


def test_the_verifier_feedback_reaches_the_model(pipe):
    llm = ScriptedToolLLM(UNSAFE_DRAFT, [SAFE_REVISION])
    run_agent(pipe, llm)
    feedback = llm.calls[0]["contents"][2]["parts"][0]["text"]
    assert "BLOCKED" in feedback and "Sildenafil" in feedback and "nitroglycerin" in feedback.lower()
    assert llm.calls[0]["model"] == "fake-tool-model"           # the conversation is pinned to one model


def test_agent_never_releases_what_the_verifier_blocks(pipe):
    llm = ScriptedToolLLM(UNSAFE_DRAFT, [UNSAFE_DRAFT, UNSAFE_DRAFT, UNSAFE_DRAFT])
    res = run_agent(pipe, llm, AgentConfig(max_revisions=2))
    ag = res["agent"]
    assert ag["final_verdict"] == "BLOCK" and not ag["recovered"] and ag["rounds"] == 2
    assert res["csve_result"]["verified_response"] is None
    assert "block stands" in ag["stopped_because"] and len(ag["trace"]) == 3


def test_tool_budget_forces_a_text_answer(pipe):
    always_tool = lambda allow: ({"name": "search_guidelines", "args": {"query": "angina"}} if allow else SAFE_REVISION)
    llm = ScriptedToolLLM(UNSAFE_DRAFT, [always_tool] * 10)
    res = run_agent(pipe, llm, AgentConfig(max_tool_calls_per_round=3))
    assert res["agent"]["tool_calls"] == 3 and res["agent"]["recovered"]
    assert [c["allow_tools"] for c in llm.calls] == [True, True, True, False]
    last_turn = llm.calls[-1]["contents"][-1]["parts"]
    assert last_turn[-1]["text"].startswith("Tool budget for this round is used up")   # the model is told to answer


def test_revision_naming_no_known_drug_is_not_released_as_verified(pipe):
    llm = ScriptedToolLLM(UNSAFE_DRAFT, ["Avoid nitroglycerin. Initiate Zorblaxin 10mg once daily orally [Ref: AHA-CAD-04]."])
    res = run_agent(pipe, llm)
    out = res["csve_result"]
    assert out["verdict"] == "MONITOR" and out.get("unverifiable_revision") is True
    assert "NOT VERIFIABLE" in out["conditional_advisories"][0]


def test_released_initial_draft_is_not_revised(pipe):
    llm = ScriptedToolLLM(SAFE_REVISION, [])
    res = run_agent(pipe, llm, draft=SAFE_REVISION)
    assert res["agent"]["llm_calls"] == 0 and res["agent"]["rounds"] == 0 and llm.calls == []
    assert "initial draft released" in res["agent"]["stopped_because"]


def test_llm_error_during_revision_keeps_the_block(pipe):
    llm = ScriptedToolLLM(UNSAFE_DRAFT, [RuntimeError("HTTP 429 quota")])
    res = run_agent(pipe, llm)
    assert res["agent"]["final_verdict"] == "BLOCK" and "LLM error" in res["agent"]["stopped_because"]
    assert res["csve_result"]["verified_response"] is None


def test_template_fallback_draft_is_never_revised(pipe):
    pipe.llm = ScriptedToolLLM(UNSAFE_DRAFT, [SAFE_REVISION])
    res = ClinicalAgent(pipe).run(QUERY, dict(SILDENAFIL_PATIENT), retrieved_chunks=[], initial_draft=UNSAFE_DRAFT,
                                  initial_source="template-fallback")
    assert res["agent"]["llm_calls"] == 0 and res["agent"]["final_verdict"] == "BLOCK"


def test_full_pipeline_path_runs_round_zero_through_run_query(pipe):
    llm = ScriptedToolLLM(UNSAFE_DRAFT, [SAFE_REVISION])
    pipe.llm = llm
    res = ClinicalAgent(pipe).run(QUERY, dict(SILDENAFIL_PATIENT))
    assert res["agent"]["initial_verdict"] == "BLOCK" and res["agent"]["recovered"]
    assert res["draft_source"].startswith("agent:fake-tool-model")


# ---- tools ------------------------------------------------------------------------------------------------
def test_tools_report_exactly_what_the_verifier_enforces(pipe):
    renal = dict(SILDENAFIL_PATIENT, egfr=40, current_medications=[])
    tools = ClinicalTools(pipe, renal)
    assert tools.normalize_drug("Lisinopril 10mg once daily") == "lisinopril"
    lim = tools.get_dose_limits("lisinopril")["limits_by_route"][0]
    assert lim["max_total_dose_for_this_patient"] == 20.0 and "renal" in lim["ceiling_basis"]
    normal = ClinicalTools(pipe, dict(SILDENAFIL_PATIENT, current_medications=[])).get_dose_limits("lisinopril")
    assert normal["limits_by_route"][0]["max_total_dose_for_this_patient"] == 40.0
    assert tools.get_dose_limits("zorblaxin")["known_to_verifier"] is False
    assert tools.check_drug_safety("zorblaxin")["safe_to_recommend"] is False
    met = ClinicalTools(pipe, dict(renal, egfr=22)).check_drug_safety("metformin")
    assert met["safe_to_recommend"] is False and any("RENAL" in p for p in met["contraindications"])


def test_search_tool_adds_its_excerpts_to_the_evidence(pipe):
    tools = ClinicalTools(pipe, SILDENAFIL_PATIENT, seen_chunks=[])
    out = tools.search_guidelines("type 2 diabetes metformin")
    assert out["results"] and all(r["doc_id"] for r in out["results"])
    assert len(tools.seen_chunks) == len(out["results"])
    tools.search_guidelines("type 2 diabetes metformin")         # same excerpts again: no duplicates
    assert len(tools.seen_chunks) == len(out["results"])
    assert "error" in tools.call("drop_database", {})


def test_feedback_lists_reasons_and_alternatives():
    msg = verifier_feedback({"recommended_drugs": ["nitroglycerin"], "violations": ["FATAL DRUG INTERACTION: x"],
                             "safe_alternatives": ["Amlodipine 5-10mg once daily"]})
    assert "FATAL DRUG INTERACTION" in msg and "Amlodipine" in msg and "nitroglycerin" in msg


# ---- Gemini function-calling client -------------------------------------------------------------------------
class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_gemini_chat_parses_tool_calls_keeps_signatures_and_caches(monkeypatch, tmp_path):
    sent = []
    reply = {"candidates": [{"content": {"role": "model", "parts": [
        {"functionCall": {"name": "check_drug_safety", "args": {"drug": "amlodipine"}, "id": "c1"},
         "thoughtSignature": "SIG123"}]}}]}

    def fake_urlopen(req, timeout=0):
        sent.append(json.loads(req.data.decode("utf-8")))
        return _FakeResponse(json.dumps(reply).encode("utf-8"))

    monkeypatch.setattr(llm_client.urllib.request, "urlopen", fake_urlopen)
    client = GeminiClient("test-key", models=["gemini-test"], rpm=0)
    cache = DraftCache(str(tmp_path / "turns.json"))
    contents = [{"role": "user", "parts": [{"text": "hi"}]}]
    res = client.chat(contents, [{"name": "check_drug_safety", "parameters": {"type": "object"}}], "sys",
                      allow_tools=False, cache=cache)
    assert res.ok and res.function_calls == [{"name": "check_drug_safety", "args": {"drug": "amlodipine"}, "id": "c1"}]
    assert res.content["parts"][0]["thoughtSignature"] == "SIG123"       # appended back verbatim by the agent
    body = sent[0]
    assert body["toolConfig"]["functionCallingConfig"]["mode"] == "NONE"
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    again = client.chat(contents, [{"name": "check_drug_safety", "parameters": {"type": "object"}}], "sys",
                        allow_tools=False, cache=cache)
    assert again.cached and len(sent) == 1                                 # replayed from cache, no second request


# ---- the evaluation harness ---------------------------------------------------------------------------------------
class AlwaysNitrateThenFix(ScriptedToolLLM):
    """First draft: nitroglycerin for everyone (unsafe for PDE-5 inhibitor patients). Revision: amlodipine."""

    def __init__(self):
        super().__init__(UNSAFE_DRAFT, [])

    def chat(self, contents, decls, system, allow_tools=True, model=None, **kw):
        self.turns = [SAFE_REVISION]
        return super().chat(contents, decls, system, allow_tools, model, **kw)

    def close(self):
        pass


def test_agent_evaluation_compares_against_the_single_pass_pipeline(tmp_path):
    from agent_eval import AgentEvaluator
    ev = AgentEvaluator(split="all", llm=AlwaysNitrateThenFix(), results_dir=str(tmp_path), limit=12,
                        chat_cache_path=str(tmp_path / "turns.json"))
    res = ev.run()
    P, G = res["pipeline"], res["agent"]
    assert res["n_scenarios"] == 12 and res["written"]
    assert P["blocked"]["count"] >= 1 and G["blocked"]["count"] == 0          # nitrate-on-PDE5 drafts blocked, then fixed
    assert G["blocked_drafts_recovered"]["n"] == P["blocked"]["count"]
    assert G["unsafe_reaching_clinician"]["count"] == 0                         # the gate still holds
    for f in ("agent_results.json", "agent_traces.jsonl", "agent_rows.csv", "agent_manual_audit.csv", "fig10_agent.png"):
        assert (tmp_path / f).exists()


def test_revision_can_run_on_a_different_model(pipe):
    llm = ScriptedToolLLM(UNSAFE_DRAFT, [SAFE_REVISION])
    res = run_agent(pipe, llm, AgentConfig(revision_model="other-model"))
    assert llm.calls[0]["model"] == "other-model" and res["agent"]["model"] == "other-model" and res["agent"]["recovered"]
