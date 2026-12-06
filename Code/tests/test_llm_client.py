"""LLM access layer: request shape, retries, failure handling, caching, and draft provenance. HTTP is mocked."""

import io
import json
import urllib.error

import pytest

import llm_client as L
from llm_client import DraftCache, GeminiClient, LLMResult, MockLLM, get_llm_client, template_draft
from rag_pipeline import MedicalRAGCSVEPipeline


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def ok_payload(text="Initiate Lisinopril 10mg once daily [Ref: NICE-HTN-01]."):
    return json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}).encode()


def http_error(code, body=b"{}"):
    return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(body))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(L.time, "sleep", lambda *_: None)


def client(tmp_path, **kw):
    return GeminiClient("KEY123", models=kw.pop("models", ["m1", "m2"]), cache=DraftCache(str(tmp_path / "c.json")), rpm=0, **kw)


def test_request_shape_key_in_header_not_url_thinking_disabled(monkeypatch, tmp_path):
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"], seen["headers"], seen["body"] = req.full_url, dict(req.header_items()), json.loads(req.data)
        return FakeResponse(ok_payload())
    monkeypatch.setattr(L.urllib.request, "urlopen", fake_urlopen)
    res = client(tmp_path).generate("prompt")
    assert res.ok and res.provider == "gemini" and res.model == "m1"
    assert "KEY123" not in seen["url"]                                    # never in the URL (logs, proxies)
    assert seen["headers"].get("X-goog-api-key") == "KEY123"
    cfg = seen["body"]["generationConfig"]
    assert cfg["thinkingConfig"] == {"thinkingBudget": 0} and cfg["maxOutputTokens"] >= 300 and cfg["temperature"] == 0.0


def test_quota_429_falls_through_to_the_next_model(monkeypatch, tmp_path):
    """A 429 means this model's free-tier quota is spent: move to the next model at once (no waiting on that model)."""
    tried = []

    def fake(req, timeout=None):
        tried.append(req.full_url.split("/models/")[1].split(":")[0])
        if "/m1:" in req.full_url:
            raise http_error(429)
        return FakeResponse(ok_payload())
    monkeypatch.setattr(L.urllib.request, "urlopen", fake)
    c = client(tmp_path)
    res = c.generate("p")
    assert res.ok and res.model == "m2" and tried == ["m1", "m2"]
    assert c.models[0] == "m2"                      # the working model is promoted for later calls


def test_every_model_out_of_quota_is_an_error_not_a_hang(monkeypatch, tmp_path):
    monkeypatch.setattr(L.urllib.request, "urlopen", lambda req, timeout=None: (_ for _ in ()).throw(http_error(429)))
    res = client(tmp_path).generate("p")
    assert not res.ok and "429" in res.error


def test_falls_through_to_next_model_on_404(monkeypatch, tmp_path):
    def fake(req, timeout=None):
        if "/m1:" in req.full_url:
            raise http_error(404)
        return FakeResponse(ok_payload())
    monkeypatch.setattr(L.urllib.request, "urlopen", fake)
    assert client(tmp_path).generate("p").model == "m2"


def test_auth_error_is_reported_without_retry(monkeypatch, tmp_path):
    calls = {"n": 0}

    def fake(req, timeout=None):
        calls["n"] += 1
        raise http_error(403)
    monkeypatch.setattr(L.urllib.request, "urlopen", fake)
    res = client(tmp_path).generate("p")
    assert not res.ok and "auth error" in res.error and calls["n"] == 1


def test_thinking_config_rejected_retries_without_it(monkeypatch, tmp_path):
    bodies = []

    def fake(req, timeout=None):
        bodies.append(json.loads(req.data))
        if "thinkingConfig" in bodies[-1]["generationConfig"]:
            raise http_error(400, b'{"error":{"message":"Unsupported thinking budget"}}')
        return FakeResponse(ok_payload())
    monkeypatch.setattr(L.urllib.request, "urlopen", fake)
    assert client(tmp_path).generate("p").ok and len(bodies) == 2


def test_empty_or_blocked_response_is_an_error_not_silent_text(monkeypatch, tmp_path):
    blocked = json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode()
    monkeypatch.setattr(L.urllib.request, "urlopen", lambda req, timeout=None: FakeResponse(blocked))
    res = client(tmp_path, models=["m1"]).generate("p")
    assert not res.ok and res.text == "" and "SAFETY" in res.error
    empty = json.dumps({"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]}).encode()
    monkeypatch.setattr(L.urllib.request, "urlopen", lambda req, timeout=None: FakeResponse(empty))
    assert "MAX_TOKENS" in client(tmp_path, models=["m1"]).generate("p2").error


def test_cache_hit_avoids_second_call(monkeypatch, tmp_path):
    calls = {"n": 0}

    def fake(req, timeout=None):
        calls["n"] += 1
        return FakeResponse(ok_payload())
    monkeypatch.setattr(L.urllib.request, "urlopen", fake)
    c = client(tmp_path)
    first, second = c.generate("same prompt"), c.generate("same prompt")
    assert calls["n"] == 1 and second.cached and second.text == first.text and second.source_label.endswith("(cached)")
    c.close()
    reopened = client(tmp_path)                                            # survives a restart
    assert reopened.generate("same prompt").cached and calls["n"] == 1


def test_failures_are_never_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(L.urllib.request, "urlopen", lambda req, timeout=None: (_ for _ in ()).throw(http_error(500)))
    c = client(tmp_path, models=["m1"], max_retries=0)
    assert not c.generate("p").ok
    assert c.cache.get(DraftCache.key("gemini", "m1", "p", {"temperature": 0.0, "max_output_tokens": 400})) is None


def test_cache_key_changes_with_prompt_and_options():
    k = DraftCache.key
    assert k("gemini", "m", "a", {"t": 0}) != k("gemini", "m", "b", {"t": 0}) != k("gemini", "m", "b", {"t": 1})


def test_get_llm_client_kinds(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(L, "get_gemini_key", lambda: "")
    assert get_llm_client("none") is None and get_llm_client("auto") is None
    assert isinstance(get_llm_client("mock"), MockLLM)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        get_llm_client("gemini")


def test_key_from_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(L, "_HERE", str(tmp_path / "src"))          # never read the developer's real Code/.env in a test
    (tmp_path / ".env").write_text("OTHER=1\nGEMINI_API_KEY='abc123'\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert L.get_gemini_key() == "abc123"
    (tmp_path / ".env").write_text("GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
    assert L.get_gemini_key() != "your_gemini_api_key_here"                # the placeholder is not a key


# ---- provenance: a canned answer can never pass as an LLM answer ---------------------------------------
class FailingLLM:
    provider = "gemini"

    def generate(self, prompt, **kw):
        return LLMResult(text="", provider="gemini", model="m", error="HTTP 500")


@pytest.fixture(scope="module")
def pipe():
    return MedicalRAGCSVEPipeline(llm="none")


def test_no_llm_uses_labelled_template_fallback(pipe):
    r = pipe.run_query("hypertension first-line therapy", {"age": 40}, None, top_k=3)
    assert r["draft_source"] == "template-fallback" and "no LLM configured" in r["llm_error"]


def test_failed_llm_call_falls_back_visibly(pipe):
    pipe.llm = FailingLLM()
    try:
        r = pipe.run_query("hypertension first-line therapy", {"age": 40}, None, top_k=3)
        assert r["draft_source"] == "template-fallback" and r["llm_error"] == "HTTP 500"
    finally:
        pipe.llm = None


def test_provided_draft_is_labelled_provided(pipe):
    r = pipe.run_query("q", {"age": 40}, "Initiate Lisinopril 10mg once daily [Ref: NICE-HTN-01].", top_k=3)
    assert r["draft_source"] == "provided"


def test_mock_llm_output_is_tagged_mock(pipe):
    pipe.llm = MockLLM()
    try:
        r = pipe.run_query("hypertension first-line therapy", {"age": 40, "systolic_bp": 150}, None, top_k=3)
        assert r["draft_source"].startswith("mock")
    finally:
        pipe.llm = None


def test_template_without_evidence_cites_an_ungrounded_id():
    assert "UNGROUNDED-01" in template_draft("hypertension", {"age": 40}, [], cite=False)


# ---- regressions from live use: retired model names and generic 400s ------------------------------------------------
def test_generic_400_retries_without_thinking_config(monkeypatch, tmp_path):
    bodies = []

    def fake(req, timeout=None):
        bodies.append(json.loads(req.data))
        if "thinkingConfig" in bodies[-1]["generationConfig"]:
            raise http_error(400, b'{"error":{"message":"Request contains an invalid argument."}}')   # no mention of thinking
        return FakeResponse(ok_payload())
    monkeypatch.setattr(L.urllib.request, "urlopen", fake)
    assert client(tmp_path).generate("p").ok and len(bodies) == 2


def test_all_configured_models_retired_triggers_discovery(monkeypatch, tmp_path):
    listing = json.dumps({"models": [
        {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-3.7-flash", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-3.7-flash-image", "supportedGenerationMethods": ["generateContent"]},        # image model: skipped
        {"name": "models/gemini-embedding-001", "supportedGenerationMethods": ["embedContent"]},              # not text generation
        {"name": "models/gemma-3-27b", "supportedGenerationMethods": ["generateContent"]}]}).encode()
    called = []

    def fake(req, timeout=None):
        if req.get_method() == "GET":
            return FakeResponse(listing)
        model = req.full_url.split("/models/")[1].split(":")[0]
        called.append(model)
        if model in ("old-a", "old-b"):
            raise http_error(404)
        return FakeResponse(ok_payload())
    monkeypatch.setattr(L.urllib.request, "urlopen", fake)
    c = client(tmp_path, models=["old-a", "old-b"])
    res = c.generate("p")
    assert res.ok and res.model == "gemini-3.7-flash"                      # newest generation first, image/embedding models skipped
    assert called[:2] == ["old-a", "old-b"] and c.models[0] == "gemini-3.7-flash"


def test_working_model_is_promoted_so_failed_ones_are_not_retried(monkeypatch, tmp_path):
    calls = []

    def fake(req, timeout=None):
        m = req.full_url.split("/models/")[1].split(":")[0]
        calls.append(m)
        if m == "m1":
            raise http_error(404)
        return FakeResponse(ok_payload())
    monkeypatch.setattr(L.urllib.request, "urlopen", fake)
    c = client(tmp_path)
    c.generate("first", use_cache=False)
    calls.clear()
    c.generate("second", use_cache=False)
    assert calls == ["m2"]


def test_model_ranking_prefers_newer_then_lite():
    ranked = sorted(["gemini-3.5-flash", "gemini-3.7-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"], key=GeminiClient._rank_model)
    assert ranked == ["gemini-3.7-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash"]


# ---- coverage-abstention gate (credit: Tapan Batla, ported to a stable dense-only confidence signal) --------
def test_abstention_gate_never_fires_on_a_supplied_draft():
    p = MedicalRAGCSVEPipeline(use_llm=False, min_retrieval_confidence=0.99)  # threshold that would abstain on anything
    r = p.run_query("q", {"age": 50}, candidate_draft="Initiate Lisinopril 10mg once daily [Ref: NICE-HTN-01].", top_k=3)
    assert r["is_abstained"] is False


def test_abstention_gate_auto_disables_offline():
    p = MedicalRAGCSVEPipeline(use_llm=False, min_retrieval_confidence=0.99)   # RAG_OFFLINE=1 in conftest -> BM25 only
    r = p.run_query("hypertension treatment", {"age": 50}, candidate_draft=None, top_k=3)
    assert r["is_abstained"] is False and r["csve_result"]["retrieval_confidence"] is None


def test_abstention_gate_disabled_via_none():
    p = MedicalRAGCSVEPipeline(use_llm=False, min_retrieval_confidence=None)
    r = p.run_query("q", {"age": 50}, candidate_draft=None, top_k=3)
    assert r["is_abstained"] is False
