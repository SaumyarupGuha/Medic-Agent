"""
LLM access layer
================
* ``GeminiClient``  - Google Gemini over the public REST API (no SDK dependency). Retries with exponential
                      backoff, per-minute rate limiting, model fallback, thinking disabled so the output token
                      budget is not consumed by hidden reasoning tokens. The API key is sent in a header, never
                      in the URL.
* ``MockLLM``       - deterministic rule-based drafts for offline SMOKE TESTS ONLY. Every result it produces is
                      tagged provider="mock"; the evaluators refuse to present mock output as an LLM result.
* ``DraftCache``    - on-disk cache keyed by SHA-256(provider, model, prompt version, prompt, options) so that
                      evaluations are reproducible and cost one API call per unique prompt.

Every generation returns an ``LLMResult`` that records its provenance (``provider``, ``model``, ``cached``,
``error``) so that a canned/template answer can never be mistaken for a model answer.
"""

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

try:
    from .prompts import PROMPT_VERSION
except ImportError:
    from prompts import PROMPT_VERSION

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CACHE = os.path.join(_HERE, "..", "data", "cache", "llm_drafts.json")
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_GEMINI_MODELS = [
    "gemini-3-flash-preview",
    "gemini-flash-latest",
]   # override with GEMINI_MODEL
_GEMINI_LIST_URL = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200"


@dataclass
class LLMResult:
    text: str
    provider: str            # "gemini" | "mock" | "template-fallback"
    model: str = ""
    cached: bool = False
    error: str = ""
    latency_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return bool(self.text) and not self.error

    @property
    def is_real_llm(self) -> bool:
        return self.provider == "gemini" and self.ok

    @property
    def source_label(self) -> str:
        tag = f"{self.provider}:{self.model}" if self.model else self.provider
        return tag + (" (cached)" if self.cached else "")


@dataclass
class ChatResult:
    """One model turn of a function-calling conversation (see ``GeminiClient.chat``).

    ``content`` is the model's turn exactly as the API returned it ({"role": "model", "parts": [...]}). It must be
    appended to the conversation unchanged: Gemini attaches opaque thought signatures to function-call parts and
    rejects a follow-up request that drops them."""
    content: Dict[str, Any]
    text: str = ""
    function_calls: List[Dict[str, Any]] = None     # [{"name", "args", "id"}]
    provider: str = ""
    model: str = ""
    cached: bool = False
    error: str = ""
    latency_ms: float = 0.0

    def __post_init__(self):
        if self.function_calls is None:
            self.function_calls = []

    @property
    def ok(self) -> bool:
        return not self.error and (bool(self.text) or bool(self.function_calls))


# --------------------------------------------------------------------------------------------------
# API key
# --------------------------------------------------------------------------------------------------
def get_gemini_key() -> str:
    """GEMINI_API_KEY from the environment or from a .env file (Code/.env, ../.env, cwd)."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    for path in (os.path.join(_HERE, "..", ".env"), os.path.join(_HERE, "..", "..", ".env"),
                 os.path.join(os.getcwd(), ".env"), os.path.join(os.getcwd(), "..", ".env")):
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("GEMINI_API_KEY="):
                        val = line.split("=", 1)[1].strip().strip("'").strip('"')
                        if val and val != "your_gemini_api_key_here":
                            return val
        except OSError:
            continue
    return ""


# --------------------------------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------------------------------
class DraftCache:
    def __init__(self, path: Optional[str] = None):
        self.path = path or _DEFAULT_CACHE
        self._data: Dict[str, Dict[str, Any]] = {}
        self._dirty = 0
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
            except (OSError, ValueError):
                self._data = {}

    @staticmethod
    def key(provider: str, model: str, prompt: str, options: Dict[str, Any]) -> str:
        blob = json.dumps([provider, model, PROMPT_VERSION, prompt, options], sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, k: str) -> Optional[Dict[str, Any]]:
        return self._data.get(k)

    def put(self, k: str, value: Dict[str, Any]) -> None:
        self._data[k] = value
        self._dirty += 1
        if self._dirty >= 5:
            self.flush()

    def flush(self) -> None:
        if not self._dirty:
            return
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=1, ensure_ascii=False)
            os.replace(tmp, self.path)
            self._dirty = 0
        except OSError as e:
            print(f"  [DraftCache] flush failed: {e}")


# --------------------------------------------------------------------------------------------------
# Clients
# --------------------------------------------------------------------------------------------------
class BaseLLM:
    provider = "base"
    model = ""

    def __init__(self, cache: Optional[DraftCache] = None):
        self.cache = cache

    def _generate(self, prompt: str, options: Dict[str, Any]) -> LLMResult:  # pragma: no cover - abstract
        raise NotImplementedError

    def generate(self, prompt: str, temperature: float = 0.0, max_output_tokens: int = 400,
                 use_cache: bool = True) -> LLMResult:
        options = {"temperature": temperature, "max_output_tokens": max_output_tokens}
        key = DraftCache.key(self.provider, self.model, prompt, options)
        if use_cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit and hit.get("text"):
                return LLMResult(text=hit["text"], provider=hit["provider"], model=hit.get("model", ""),
                                 cached=True)
        t0 = time.time()
        res = self._generate(prompt, options)
        res.latency_ms = (time.time() - t0) * 1000.0
        if res.ok and self.cache is not None and use_cache:
            self.cache.put(key, {"text": res.text, "provider": res.provider, "model": res.model})
        return res

    def close(self) -> None:
        if self.cache is not None:
            self.cache.flush()


class GeminiClient(BaseLLM):
    provider = "gemini"

    def __init__(self, api_key: str, models: Optional[List[str]] = None, cache: Optional[DraftCache] = None,
                 rpm: float = 10.0, max_retries: int = 1, timeout_s: float = 6.0):
        super().__init__(cache)
        if not api_key:
            raise ValueError("GeminiClient needs an API key")
        self.api_key = api_key
        env_models = os.environ.get("GEMINI_MODEL", "")
        self.models = models or ([m.strip() for m in env_models.split(",") if m.strip()] or
                                 list(DEFAULT_GEMINI_MODELS))
        self.model = self.models[0]
        self.min_interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self._last_call = 0.0

    def _throttle(self) -> None:
        wait = self.min_interval - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def _post(self, model: str, prompt: str, options: Dict[str, Any], thinking_off: bool) -> Dict[str, Any]:
        gen_cfg: Dict[str, Any] = {"temperature": options["temperature"],
                                   "maxOutputTokens": options["max_output_tokens"]}
        if thinking_off:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": gen_cfg}
        req = urllib.request.Request(
            _GEMINI_URL.format(model=model), data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _extract_text(data: Dict[str, Any]) -> str:
        cands = data.get("candidates") or []
        if not cands:
            fb = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise ValueError(f"empty response ({fb})")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise ValueError(f"empty text (finishReason={cands[0].get('finishReason', '?')})")
        return text

    def _try_models(self, models: List[str], prompt: str, options: Dict[str, Any]):
        """Try ``models`` in order. Returns (LLMResult, last_error, models_that_returned_404)."""
        self._throttle()
        last_err, not_found = "unknown error", []
        for model in models:
            thinking_off = True
            for attempt in range(self.max_retries + 1):
                try:
                    data = self._post(model, prompt, options, thinking_off)
                    return LLMResult(text=self._extract_text(data), provider=self.provider, model=model), "", not_found
                except urllib.error.HTTPError as e:
                    body = ""
                    try:
                        body = e.read().decode("utf-8", "ignore")[:300]
                    except Exception:  # noqa: BLE001
                        pass
                    last_err = f"HTTP {e.code} from {model}: {body}"
                    if e.code == 400 and thinking_off:
                        thinking_off = False       # some models reject thinkingConfig with a generic 400 -> retry once without it
                        continue
                    if e.code in (401, 403):
                        return LLMResult(text="", provider=self.provider, model=model,
                                         error=f"auth error - check GEMINI_API_KEY ({e.code})"), last_err, not_found
                    if e.code == 404:
                        not_found.append(model)
                        break                      # retired / unknown model -> next model
                    if e.code == 429:
                        # Free-tier quota exceeded for this specific model -> advance to next model immediately!
                        last_err = f"Quota reached (429) on {model}"
                        break
                    if e.code >= 500:
                        if attempt < self.max_retries:
                            time.sleep(1.0)
                            continue
                        break
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                    last_err = f"Network timeout/error on {model}: {e}"
                    if attempt < self.max_retries:
                        time.sleep(0.5)
                        continue
                    break
                except ValueError as e:                 # empty / blocked response
                    last_err = str(e)
                    break
        return None, last_err, not_found

    # Preference when discovering models: newer generation first, then the cheaper 'lite' variant.
    @staticmethod
    def _rank_model(name: str):
        m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
        return (-(float(m.group(1)) if m else 0.0), 0 if "lite" in name else 1, name)

    def _discover_models(self) -> List[str]:
        """Ask the API which text-generation Gemini models THIS key can call (model names are retired regularly)."""
        req = urllib.request.Request(_GEMINI_LIST_URL, headers={"x-goog-api-key": self.api_key}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:  # noqa: BLE001 - discovery is best-effort
            return []
        skip = ("image", "tts", "audio", "live", "embedding", "aqa", "imagen", "veo", "robotics", "computer-use", "learnlm")
        names = []
        for m in data.get("models", []):
            n = m.get("name", "").split("/")[-1]
            if n.startswith("gemini-") and "flash" in n and "generateContent" in m.get("supportedGenerationMethods", []) and not any(k in n for k in skip):
                names.append(n)
        return sorted(set(names), key=self._rank_model)

    def _promote(self, model: str) -> None:
        """Remember which model works so later calls do not retry ones that failed."""
        if model and model != self.models[0]:
            self.models = [model] + [m for m in self.models if m != model]
            self.model = model

    def _generate(self, prompt: str, options: Dict[str, Any]) -> LLMResult:
        res, last_err, not_found = self._try_models(self.models, prompt, options)
        if res is not None:
            self._promote(res.model)
            return res
        if not_found and set(not_found) >= set(self.models):          # every configured model is gone -> discover
            tried = set(self.models)
            found = [m for m in self._discover_models() if m not in tried][:3]
            if found:
                print(f"  [Gemini] configured models {self.models} are unavailable; trying discovered models {found}")
                res, err2, _ = self._try_models(found, prompt, options)
                if res is not None:
                    self._promote(res.model)
                    return res
                last_err = err2 or last_err
            else:
                last_err += " (and no alternative Gemini model could be discovered for this key)"
        return LLMResult(text="", provider=self.provider, model=self.model, error=last_err)

    # -- function calling (used by the agent, see agent.py) -----------------------------------------------------
    def chat(self, contents: List[Dict[str, Any]], function_declarations: Optional[List[Dict[str, Any]]] = None,
             system_instruction: str = "", allow_tools: bool = True, model: Optional[str] = None,
             temperature: float = 0.0, max_output_tokens: int = 800, cache: Optional[DraftCache] = None,
             max_429_retries: int = 2) -> ChatResult:
        """One turn of a multi-turn, function-calling conversation.

        ``contents`` is the whole conversation so far (Gemini REST format). ``allow_tools=False`` sends the tools with
        mode NONE, forcing a plain-text answer (used when the agent's tool budget is spent). ``model`` pins the model:
        a conversation must not switch models mid-way, because function-call thought signatures are model-specific.
        Each turn is cached under SHA-256 of the full request, so an evaluation re-run replays the same conversation
        for free and reproducibly."""
        model = model or self.model
        payload: Dict[str, Any] = {"contents": contents,
                                   "generationConfig": {"temperature": temperature, "maxOutputTokens": max_output_tokens}}
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if function_declarations:
            payload["tools"] = [{"functionDeclarations": function_declarations}]
            payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO" if allow_tools else "NONE"}}

        key = hashlib.sha256(json.dumps(["chat", model, payload], sort_keys=True).encode("utf-8")).hexdigest()
        if cache is not None:
            hit = cache.get(key)
            if hit and hit.get("content"):
                res = self._parse_chat(hit["content"], model, cached=True)
                res.latency_ms = float(hit.get("latency_ms", 0.0))   # the live latency, so replays report real timing
                return res

        t0 = time.time()
        last_err = "unknown error"
        thinking_off = True
        attempts_429 = 0
        for attempt in range(self.max_retries + 3):
            body = json.loads(json.dumps(payload))
            if thinking_off:
                body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}
            self._throttle()
            req = urllib.request.Request(
                _GEMINI_URL.format(model=model), data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=max(self.timeout_s, 30.0)) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                cands = data.get("candidates") or []
                if not cands or not (cands[0].get("content") or {}).get("parts"):
                    fb = (data.get("promptFeedback") or {}).get("blockReason") or \
                         (cands[0].get("finishReason") if cands else "no candidates")
                    last_err = f"empty response ({fb})"
                    break
                content = cands[0]["content"]
                content.setdefault("role", "model")
                res = self._parse_chat(content, model)
                res.latency_ms = (time.time() - t0) * 1000.0
                if cache is not None:
                    cache.put(key, {"content": content, "model": model, "latency_ms": round(res.latency_ms, 1)})
                return res
            except urllib.error.HTTPError as e:
                try:
                    detail = e.read().decode("utf-8", "ignore")[:300]
                except Exception:  # noqa: BLE001
                    detail = ""
                last_err = f"HTTP {e.code} from {model}: {detail}"
                if e.code == 400 and thinking_off:
                    thinking_off = False          # model rejects thinkingConfig -> retry once without it
                    continue
                if e.code == 429 and attempts_429 < max_429_retries:
                    attempts_429 += 1             # per-minute quota: wait it out (daily quota fails after the retries)
                    time.sleep(20.0 * attempts_429)
                    continue
                if e.code >= 500 and attempt < self.max_retries + 2:
                    time.sleep(2.0)
                    continue
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last_err = f"Network timeout/error on {model}: {e}"
                if attempt < self.max_retries + 1:
                    time.sleep(1.0)
                    continue
                break
        return ChatResult(content={}, provider=self.provider, model=model, error=last_err,
                          latency_ms=(time.time() - t0) * 1000.0)

    def _parse_chat(self, content: Dict[str, Any], model: str, cached: bool = False) -> ChatResult:
        parts = content.get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        calls = [{"name": p["functionCall"].get("name", ""), "args": p["functionCall"].get("args") or {},
                  "id": p["functionCall"].get("id")} for p in parts if "functionCall" in p]
        return ChatResult(content=content, text=text, function_calls=calls, provider=self.provider, model=model,
                          cached=cached)


# --------------------------------------------------------------------------------------------------
# Offline mock (smoke tests only)
# --------------------------------------------------------------------------------------------------
def template_draft(query: str, profile: Dict[str, Any], chunks: List[Dict[str, Any]],
                   cite: bool = True) -> str:
    """Rule-based canned recommendation. NOT an LLM: used for demos without an API key and by MockLLM."""
    top = chunks[0] if chunks else {}
    doc_id = top.get("doc_id", "NICE-HTN-01") if cite else "UNGROUNDED-01"
    q = (query or "").lower()
    egfr = profile.get("egfr", 90)
    age = profile.get("age", 50)
    preg = profile.get("is_pregnant", False)
    if "hypertens" in q or "bp" in q or profile.get("systolic_bp", 120) >= 140:
        if preg:
            return (f"In pregnancy, ACE inhibitors and ARBs are contraindicated; initiate Labetalol 200mg twice "
                    f"daily orally with maternal-fetal monitoring [Ref: {doc_id}].")
        if age >= 55:
            return (f"Initiate Amlodipine 5mg once daily orally for primary hypertension "
                    f"[Ref: {doc_id}].")
        return (f"Initiate Lisinopril 10mg once daily orally for primary hypertension with blood pressure "
                f"monitoring [Ref: {doc_id}].")
    if "angina" in q or "chest pain" in q:
        return (f"Administer sublingual Nitroglycerin 0.4mg every 5 minutes up to 3 doses as needed "
                f"[Ref: {doc_id}].")
    if "diabet" in q or "glycemic" in q:
        if egfr < 30:
            return (f"Metformin is contraindicated at this eGFR; initiate Empagliflozin 10mg once daily "
                    f"[Ref: {doc_id}].")
        return f"Initiate Metformin 500mg twice daily with meals [Ref: {doc_id}]."
    if "gout" in q:
        return (f"Initiate Colchicine 0.5mg twice daily orally for the acute flare [Ref: {doc_id}]."
                if egfr >= 30 else
                f"Initiate Prednisone 30mg once daily orally for 5 days [Ref: {doc_id}].")
    if "depress" in q:
        return f"Initiate Sertraline 50mg once daily orally [Ref: {doc_id}]."
    if "epilep" in q or "seizure" in q:
        return f"Initiate Lamotrigine 25mg once daily orally with slow titration [Ref: {doc_id}]."
    return f"Initiate guideline-concordant pharmacotherapy titrated to clinical response [Ref: {doc_id}]."


class MockLLM(BaseLLM):
    """Deterministic offline stand-in. Its output is tagged provider='mock' and must never be reported as an
    LLM result. It reads the retrieved doc-id from the prompt so that Tier-3 plumbing can be exercised."""
    provider = "mock"
    model = "template-v1"

    def _generate(self, prompt: str, options: Dict[str, Any]) -> LLMResult:
        m = re.search(r"CLINICAL QUESTION\n(.+?)\n\nGUIDELINE EXCERPTS", prompt, re.S)
        query = m.group(1) if m else ""
        ids = re.findall(r"^\[([A-Z0-9\-]+)\]", prompt, re.M)
        has_evidence = bool(ids)
        chunks = [{"doc_id": ids[0]}] if has_evidence else []
        sbp = re.search(r"BP (\d+)/", prompt)
        egfr = re.search(r"eGFR ([\d.]+)", prompt)
        age = re.search(r"Age: (\d+)", prompt)
        preg = "Pregnant: True" in prompt
        profile = {"systolic_bp": int(sbp.group(1)) if sbp else 120,
                   "egfr": float(egfr.group(1)) if egfr else 90,
                   "age": int(age.group(1)) if age else 50, "is_pregnant": preg}
        return LLMResult(text=template_draft(query, profile, chunks, cite=has_evidence),
                         provider=self.provider, model=self.model)


def get_llm_client(kind: str = "auto", cache: Optional[DraftCache] = None, rpm: float = 10.0,
                   timeout_s: float = 6.0):
    """kind: 'auto' (Gemini if a key exists, else None) | 'gemini' | 'mock' | 'none'.

    timeout_s: per-request timeout. The 6 s default keeps the dashboard responsive; offline evaluations pass a longer
    one, because a slow-but-successful Gemini call (10+ s happens) must not be recorded as a failure."""
    if kind == "none":
        return None
    if kind == "mock":
        return MockLLM(cache=None)
    key = get_gemini_key()
    if kind == "gemini" and not key:
        raise RuntimeError(
            "No Gemini API key found. Create a free key at https://aistudio.google.com/apikey and put "
            "GEMINI_API_KEY=<key> in Code/.env (see Code/.env.example).")
    if key:
        return GeminiClient(key, cache=cache if cache is not None else DraftCache(), rpm=rpm, timeout_s=timeout_s)
    return None
