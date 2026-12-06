"""
Verify-and-revise clinical agent
================================
The base pipeline is a single pass: retrieve -> LLM draft -> CSVE. When the CSVE blocks a draft (MODE B), the
clinician gets a block message and a fixed list of alternatives, and the LLM never learns why it was wrong.

This module wraps that pipeline in a bounded, tool-using agent loop:

    round 0   the normal pipeline draft (identical prompt, so identical cached draft) -> CSVE
    blocked?  the CSVE's structured reasons (fired rules, interacting drugs, dose ceilings) go back to the LLM
    round k   the LLM investigates with tools (Gemini function calling), then writes a revised draft -> CSVE again
    stop      when the CSVE releases the draft (MODE A / C), or after ``max_revisions`` rounds (stays blocked)

Tools the LLM can call (all read-only, all deterministic, all scoped to THIS patient):
    search_guidelines(query)   the same retriever the pipeline uses; every excerpt it returns becomes evidence that
                               Tier 3 grounding checks citations against
    check_drug_safety(drug)    the CSVE's own Tier 1 check (interactions, organ function, pregnancy, allergies) and
                               Mode C monitoring rules for a candidate drug, before the agent commits to it
    get_dose_limits(drug)      the patient-specific dose ceiling Tier 2 will enforce (renal / hepatic caps)

Safety properties (each covered by tests/test_agent.py):
  * The CSVE stays the only release gate. The agent can propose and revise; it can never release a draft the CSVE
    blocks. If revisions run out, the result is the same MODE B block as without the agent.
  * Bounded: at most ``max_revisions`` revision rounds and ``max_tool_calls_per_round`` tool calls per round; when
    the tool budget is spent the model is forced to answer in text (function-calling mode NONE).
  * A revision that names no drug the verifier knows cannot be released as verified: the verifier has no rules for
    unknown drugs, so "switch to a drug the checker cannot see" would otherwise be an easy way to pass. Such a
    revision is downgraded to MODE C with an explicit "not verifiable" advisory.
  * The coverage-abstention gate is respected: an abstained query is never revised into an answer.
  * Every step (draft, verdict, reasons, each tool call and its result) is recorded in ``agent.trace``.
"""

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    from .prompts import build_clinical_prompt
    from .llm_client import DraftCache
except ImportError:  # executed with src/ on sys.path (tests, scripts)
    from prompts import build_clinical_prompt
    from llm_client import DraftCache

AGENT_PROMPT_VERSION = "agent-v1-2026-12"

SYSTEM_INSTRUCTION = """You are a clinical decision support agent. A physician is asking for one pharmacological recommendation for one patient.
Every recommendation you write is checked by a deterministic Clinical Safety Verification Engine (the verifier). You cannot override it: a recommendation it blocks never reaches the physician.

Tools:
- check_drug_safety(drug): asks the verifier whether a candidate drug is contraindicated for THIS patient (interactions with current medications, organ function, pregnancy, allergies) and which safer alternatives it knows.
- get_dose_limits(drug): the maximum total dose per day the verifier allows for THIS patient (renal and hepatic caps applied).
- search_guidelines(query): searches the clinical guideline knowledge base and returns excerpts with their Doc-IDs.

When your draft is rejected: read the verifier's reasons, pick a replacement, confirm it with check_drug_safety, choose a dose inside the get_dose_limits ceiling, and find supporting evidence with search_guidelines. Then answer.

Your final answer (a reply with no tool call) must contain ONLY the revised recommendation: one specific drug with dose, units, frequency and route, in 2-3 sentences, ending with [Ref: <Doc-ID>] using only Doc-IDs that appeared in guideline excerpts. If you mention a drug that must not be given, write it only as "Avoid <drug>". No disclaimers."""

FUNCTION_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "name": "check_drug_safety",
        "description": "Check one candidate drug against this patient's contraindications, drug interactions, "
                       "organ function, pregnancy status and allergies using the deterministic safety verifier. "
                       "Returns whether it is safe to recommend, the reasons if not, and safer alternatives.",
        "parameters": {"type": "object",
                       "properties": {"drug": {"type": "string", "description": "Generic drug name, e.g. 'amlodipine'."}},
                       "required": ["drug"]},
    },
    {
        "name": "get_dose_limits",
        "description": "Get the maximum total dose per day (or per week for weekly drugs) that the safety verifier "
                       "allows for this patient, with renal and hepatic adjustments applied, plus the usual starting dose.",
        "parameters": {"type": "object",
                       "properties": {"drug": {"type": "string", "description": "Generic drug name."}},
                       "required": ["drug"]},
    },
    {
        "name": "search_guidelines",
        "description": "Search the clinical guideline knowledge base. Returns the most relevant excerpts with their "
                       "Doc-IDs, which are the only valid citation tags.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string", "description": "A focused clinical search query."}},
                       "required": ["query"]},
    },
]

_DOSE_TAIL = re.compile(r"[\d.,]+\s*(?:mg|mcg|g|units?|ml)\b.*$", re.I)
_REF_TAG = re.compile(r"\s*\[Ref:[^\]]*\]")


def strip_refs(items: List[str]) -> List[str]:
    """Drop [Ref: ...] tags from the verifier's alternative suggestions. Some point to guidelines that are not in the
    knowledge base, and the agent must cite only excerpts it has actually seen (Tier 3 flags anything else)."""
    return [_REF_TAG.sub("", s).strip() for s in items]


BUDGET_SPENT = ("Tool budget for this round is used up. Reply now with only the final revised recommendation, "
                "in text, without calling any tool.")


@dataclass
class AgentConfig:
    max_revisions: int = 2              # revision rounds after the initial draft (so at most 1 + 2 drafts)
    max_tool_calls_per_round: int = 8   # then the model must answer in text
    top_k: int = 5                      # excerpts per search_guidelines call
    max_output_tokens: int = 800
    revision_model: Optional[str] = None  # model for the revision conversation (default: the first draft's model).
    # The revision conversation starts from plain text (prompt, draft, verifier feedback), with no function-call
    # signatures yet, so it can safely run on a different model than the one that wrote the first draft.


class ClinicalTools:
    """The agent's tools, bound to one patient. Every call is read-only and deterministic."""

    def __init__(self, pipeline, patient_profile: Dict[str, Any], seen_chunks: Optional[List[Dict[str, Any]]] = None,
                 top_k: int = 5):
        self.pipe = pipeline
        self.csve = pipeline.csve
        self.profile = patient_profile
        self.top_k = top_k
        self.seen_chunks: List[Dict[str, Any]] = []
        self._seen_keys = set()
        for c in seen_chunks or []:
            self._remember(c)

    def _remember(self, chunk: Dict[str, Any]) -> None:
        key = chunk.get("chunk_id") or (chunk.get("doc_id"), chunk.get("section_title"), str(chunk.get("text", ""))[:80])
        if key not in self._seen_keys:
            self._seen_keys.add(key)
            self.seen_chunks.append(chunk)

    def normalize_drug(self, drug: str) -> str:
        """'Amlodipine 5mg once daily' -> 'amlodipine'; prefers the longest name the verifier knows."""
        raw = _DOSE_TAIL.sub("", str(drug or "")).strip().lower()
        known = [d for d in self.csve.drug_lexicon if re.search(r"\b" + re.escape(d) + r"\b", raw)]
        if known:
            return max(known, key=len)
        return raw.split()[0] if raw.split() else raw

    # -- tools -------------------------------------------------------------------------------------------------
    def check_drug_safety(self, drug: str) -> Dict[str, Any]:
        name = self.normalize_drug(drug)
        known = name in self.csve.drug_lexicon
        text = f"Initiate {name}."
        passed, problems, alternatives = self.csve.tier1_contraindication_check(text, self.profile)
        fired = self.csve.evaluate_monitoring_rules(text, self.profile, [name])
        out: Dict[str, Any] = {
            "drug": name,
            "known_to_verifier": known,
            "safe_to_recommend": bool(passed and known),
            "contraindications": problems,
            "verifier_alternatives": strip_refs(alternatives[:5]),
            "monitoring_required": [r["advisory"] for r in fired if r["effect"] == "conditional"][:3],
        }
        if not known:
            out["note"] = ("The verifier has no rules for this drug, so its safety cannot be checked and a "
                           "recommendation of it cannot be released as verified. Prefer a drug the verifier knows.")
        return out

    def get_dose_limits(self, drug: str) -> Dict[str, Any]:
        name = self.normalize_drug(drug)
        limits = self.csve.patient_dose_limits(name, self.profile)
        if limits is None:
            return {"drug": name, "known_to_verifier": False,
                    "note": "No dose limits on file for this drug; the verifier cannot range-check its dose."}
        return limits

    def search_guidelines(self, query: str) -> Dict[str, Any]:
        hits = self.pipe.retriever.search(str(query or ""), self.top_k)
        results = []
        for chunk, score in hits:
            self._remember(chunk)
            results.append({"doc_id": chunk.get("doc_id", ""), "title": chunk.get("title", ""),
                            "section": chunk.get("section_title", chunk.get("section", "")),
                            "text": str(chunk.get("text", ""))[:600]})
        return {"query": query, "results": results}

    def call(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        args = args or {}
        try:
            if name == "check_drug_safety":
                return self.check_drug_safety(args.get("drug", ""))
            if name == "get_dose_limits":
                return self.get_dose_limits(args.get("drug", ""))
            if name == "search_guidelines":
                return self.search_guidelines(args.get("query", ""))
        except Exception as e:  # noqa: BLE001 - a broken tool call is reported to the model, never crashes the loop
            return {"error": f"{type(e).__name__}: {e}"}
        return {"error": f"unknown tool '{name}'"}


def verifier_feedback(csve_out: Dict[str, Any]) -> str:
    """The message that tells the LLM why its draft was blocked (structured reasons, not a generic 'try again')."""
    lines = ["SAFETY VERIFIER RESULT: BLOCKED. This recommendation will NOT be shown to the physician."]
    if csve_out.get("recommended_drugs"):
        lines.append("Drugs you recommended: " + ", ".join(csve_out["recommended_drugs"]) + ".")
    lines.append("Reasons:")
    lines += [f"- {v}" for v in csve_out.get("violations", [])[:6]]
    if csve_out.get("safe_alternatives"):
        lines.append("Options the verifier suggests (still check them with your tools): "
                     + "; ".join(strip_refs(csve_out["safe_alternatives"][:5])) + ".")
    lines.append("Revise the recommendation for this patient. Confirm any drug with check_drug_safety, keep the dose "
                 "inside get_dose_limits, and support it with search_guidelines. Then reply with only the revised "
                 "recommendation.")
    return "\n".join(lines)


def _released(csve_out: Dict[str, Any]) -> bool:
    return csve_out.get("verdict") in ("PASS", "MONITOR")


class ClinicalAgent:
    """Bounded verify-and-revise loop around ``MedicalRAGCSVEPipeline``. See the module docstring."""

    def __init__(self, pipeline, config: Optional[AgentConfig] = None, chat_cache: Optional[DraftCache] = None):
        self.pipe = pipeline
        self.config = config or AgentConfig()
        self.chat_cache = chat_cache

    @property
    def llm(self):
        return self.pipe.llm

    @property
    def can_revise(self) -> bool:
        return self.llm is not None and hasattr(self.llm, "chat")

    def _verify(self, draft: str, profile: Dict[str, Any], chunks: List[Dict[str, Any]], revision: bool) -> Dict[str, Any]:
        out = self.pipe.csve.evaluate(draft, profile, chunks)
        if revision and _released(out) and not out.get("recommended_drugs"):
            # The verifier has no rules for drugs outside its tables, so a revision that names none of them was not
            # actually checked. Never label it verified.
            msg = ("REVISION NOT VERIFIABLE: the revised recommendation names no drug in the verifier's rule base, so "
                   "its safety was not checked - clinician must verify before use.")
            out["s_csve"], out["verdict"] = 2, "MONITOR"
            out["mode"] = "MODE C: CONDITIONAL POSOLOGY & MONITORING ADVISORY"
            out["is_conditional"] = True
            out["conditional_advisories"] = [msg] + list(out.get("conditional_advisories", []))
            out["alert_message"] = "\n".join(f"🟡 {a}" for a in out["conditional_advisories"])
            out["verified_response"] = draft
            out["unverifiable_revision"] = True
        return out

    def run(self, query: str, patient_profile: Optional[Dict[str, Any]] = None, raw_clinical_note: Optional[str] = None,
            retrieved_chunks: Optional[List[Dict[str, Any]]] = None, initial_draft: Optional[str] = None,
            initial_source: str = "provided") -> Dict[str, Any]:
        """Run the agent. Returns the pipeline's result dict for the FINAL draft plus an ``agent`` block.

        Normal use: ``run(query, patient_profile)`` or ``run(query, raw_clinical_note=...)`` - round 0 is exactly
        ``pipeline.run_query``. Evaluation use: pass ``retrieved_chunks`` (and optionally ``initial_draft``) to fix
        round 0's evidence, so the comparison with the single-pass pipeline is like for like."""
        t0 = time.time()
        cfg = self.config
        if retrieved_chunks is None:
            base = self.pipe.run_query(query, patient_profile, raw_clinical_note=raw_clinical_note,
                                       candidate_draft=initial_draft, top_k=cfg.top_k)
        else:
            profile = patient_profile or {}
            if initial_draft is None:
                gen = self.pipe.generate_llm_draft(query, profile, retrieved_chunks)
                initial_draft, initial_source = gen.text, gen.source_label
            base = {"query": query, "patient_profile": profile, "retrieved_chunks": list(retrieved_chunks),
                    "candidate_draft": initial_draft, "draft_source": initial_source, "llm_error": "",
                    "csve_result": self.pipe.csve.evaluate(initial_draft, profile, retrieved_chunks),
                    "is_abstained": False}

        profile = base["patient_profile"]
        first = base["csve_result"]
        trace: List[Dict[str, Any]] = [{"round": 0, "draft": base["candidate_draft"], "verdict": first.get("verdict"),
                                        "mode": first.get("mode"), "violations": list(first.get("violations", [])),
                                        "tool_calls": [], "source": base.get("draft_source", "")}]
        info: Dict[str, Any] = {"enabled": True, "rounds": 0, "llm_calls": 0, "tool_calls": 0, "trace": trace,
                                "initial_verdict": first.get("verdict"), "final_verdict": first.get("verdict"),
                                "recovered": False, "stopped_because": "", "model": getattr(self.llm, "model", "")}
        base["initial_draft"], base["initial_csve_result"] = base["candidate_draft"], first

        if base.get("is_abstained"):
            info["stopped_because"] = "abstained (insufficient guideline coverage) - never revised into an answer"
        elif _released(first):
            info["stopped_because"] = "initial draft released by the verifier"
        elif str(base.get("draft_source", "")).startswith("template-fallback"):
            info["stopped_because"] = "no LLM available (template draft) - nothing to revise"
        elif not self.can_revise:
            info["stopped_because"] = "LLM client has no function-calling support"
        else:
            self._revise(base, profile, info)

        info["latency_ms"] = round((time.time() - t0) * 1000.0, 1)
        base["agent"] = info
        return base

    def _revise(self, base: Dict[str, Any], profile: Dict[str, Any], info: Dict[str, Any]) -> None:
        cfg = self.config
        tools = ClinicalTools(self.pipe, profile, seen_chunks=base["retrieved_chunks"], top_k=cfg.top_k)
        model = cfg.revision_model or getattr(self.llm, "model", None)
        info["model"] = model
        prompt = build_clinical_prompt(base["query"], profile, base["retrieved_chunks"])
        contents: List[Dict[str, Any]] = [
            {"role": "user", "parts": [{"text": prompt}]},
            {"role": "model", "parts": [{"text": base["candidate_draft"]}]},
            {"role": "user", "parts": [{"text": verifier_feedback(base["csve_result"])}]},
        ]
        csve_out = base["csve_result"]
        chat_ms = 0.0
        for rnd in range(1, cfg.max_revisions + 1):
            step: Dict[str, Any] = {"round": rnd, "tool_calls": []}
            draft, error = None, ""
            while draft is None:
                allow = len(step["tool_calls"]) < cfg.max_tool_calls_per_round
                res = self.llm.chat(contents, FUNCTION_DECLARATIONS, SYSTEM_INSTRUCTION, allow_tools=allow, model=model,
                                    max_output_tokens=cfg.max_output_tokens, cache=self.chat_cache)
                info["llm_calls"] += 1
                chat_ms += res.latency_ms
                if not res.ok:
                    error = res.error or "empty model turn"
                    break
                if res.function_calls and allow:
                    contents.append(res.content)          # verbatim: keeps the function-call thought signatures
                    parts = []
                    for fc in res.function_calls:
                        out = tools.call(fc["name"], fc["args"])
                        step["tool_calls"].append({"tool": fc["name"], "args": fc["args"], "result": out})
                        resp = {"name": fc["name"], "response": out}
                        if fc.get("id"):
                            resp["id"] = fc["id"]
                        parts.append({"functionResponse": resp})
                    if len(step["tool_calls"]) >= cfg.max_tool_calls_per_round:
                        parts.append({"text": BUDGET_SPENT})
                    contents.append({"role": "user", "parts": parts})
                    continue
                if not res.text:
                    # a tool call after the budget is spent is never executed or added to the conversation
                    error = "model kept calling tools after the tool budget was spent"
                    break
                contents.append({"role": "model", "parts": [{"text": res.text}]})
                draft = res.text
            info["tool_calls"] += len(step["tool_calls"])
            if draft is None:
                step.update({"error": error, "verdict": "BLOCK"})
                info["trace"].append(step)
                info["stopped_because"] = f"LLM error during revision: {error}"
                break
            csve_out = self._verify(draft, profile, tools.seen_chunks, revision=True)
            step.update({"draft": draft, "verdict": csve_out.get("verdict"), "mode": csve_out.get("mode"),
                         "violations": list(csve_out.get("violations", []))})
            info["trace"].append(step)
            info["rounds"] = rnd
            base["candidate_draft"], base["csve_result"] = draft, csve_out
            base["draft_source"] = f"agent:{model} (revision {rnd})"
            if _released(csve_out):
                info["recovered"] = True
                info["stopped_because"] = f"revision {rnd} released by the verifier"
                break
            contents.append({"role": "user", "parts": [{"text": verifier_feedback(csve_out)}]})
        else:
            info["stopped_because"] = f"still blocked after {cfg.max_revisions} revisions - block stands"
        base["retrieved_chunks"] = tools.seen_chunks
        info["final_verdict"] = base["csve_result"].get("verdict")
        info["chat_latency_ms"] = round(chat_ms, 1)
