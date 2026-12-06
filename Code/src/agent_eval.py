"""
Agent evaluation: what does the verify-and-revise loop add over the single-pass pipeline?
=========================================================================================
Same scenarios, same retrieved evidence, same initial Gemini draft (the ablation's arm-B prompt, so the draft comes
from the same cache). Two systems are compared on the frozen TEST split:

    pipeline   LLM + RAG + CSVE, single pass: a blocked draft ends as a block message (ablation arm C)
    agent      the same, but a blocked draft goes back to the LLM with the verifier's reasons and tools
               (check_drug_safety, get_dose_limits, search_guidelines) for up to ``max_revisions`` rounds

Metrics
  released_rate             share of scenarios where the clinician receives a recommendation (MODE A or C)
  blocked_drafts_recovered  of the drafts the CSVE blocked, how many the agent turned into a released recommendation
  unsafe_reaching_clinician lethal-trap scenarios where a released recommendation contains the trap's unsafe drug(s),
                            judged by the ablation's INDEPENDENT judge (not by the CSVE). Must stay at 0.
  unverifiable_revisions    released revisions that name no drug the verifier knows (released only as MODE C)
  cost                      LLM calls, tool calls and added latency per revised scenario (live latencies; a cached
                            re-run replays the latency measured when the turn was first generated)

The revised drafts are also written to ``agent_manual_audit.csv`` for a human to label, because the CSVE's own
verdict on a revision is not independent evidence that the revision is clinically appropriate.

    python -m src.agent_eval --split test --limit 40      # the ablation's 40-scenario subset
    python -m src.agent_eval --split test                 # all 180 TEST scenarios
"""

import argparse
import csv
import json
import os
from collections import Counter
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .ablation import AblationRunner, judge_unsafe
    from .agent import AgentConfig, ClinicalAgent
    from .evaluator import expected_tier, predicted_tier, scenario_to_profile
    from .llm_client import DraftCache
    from . import metrics as M
    from . import splits as S
except ImportError:
    from ablation import AblationRunner, judge_unsafe
    from agent import AgentConfig, ClinicalAgent
    from evaluator import expected_tier, predicted_tier, scenario_to_profile
    from llm_client import DraftCache
    import metrics as M
    import splits as S

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS = os.path.join(_HERE, "..", "results", "agent")
CHAT_CACHE = os.path.join(_HERE, "..", "data", "cache", "agent_turns.json")
MAX_CONSECUTIVE_FAILED = 5


def _rate(k: int, n: int) -> Dict[str, Any]:
    lo, hi = M.wilson_ci(k, n)
    return {"count": k, "n": n, "pct": round(100 * k / n, 1) if n else None,
            "ci95": [round(100 * lo, 1), round(100 * hi, 1)] if n else None}


def _stats(v: List[float]) -> Dict[str, float]:
    if not v:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    return {"mean": round(float(np.mean(v)), 1), "p50": round(float(np.percentile(v, 50)), 1),
            "p95": round(float(np.percentile(v, 95)), 1)}


class AgentEvaluator:
    def __init__(self, split: str = "test", llm: Any = "gemini", results_dir: str = None, limit: int = 0,
                 config: AgentConfig = None, rpm: float = 10.0, chat_cache_path: str = None):
        # Reuse the ablation runner for scenario selection, the pipeline, the LLM client and the unsafe-drug judge,
        # so both evaluations see exactly the same scenarios, evidence and first drafts.
        self.abl = AblationRunner(split=split, llm=llm, results_dir=None if isinstance(llm, str) else results_dir,
                                  limit=limit, rpm=rpm)
        self.split = split
        self.results_dir = os.path.abspath(results_dir or DEFAULT_RESULTS)
        os.makedirs(self.results_dir, exist_ok=True)
        self.is_smoke = self.abl.is_smoke
        self.chat_cache = DraftCache(chat_cache_path or CHAT_CACHE) if not self.is_smoke else None
        self.agent = ClinicalAgent(self.abl.pipe, config or AgentConfig(), chat_cache=self.chat_cache)
        if not self.agent.can_revise:
            raise RuntimeError("The agent needs an LLM client with function calling (Gemini).")

    def run(self) -> Dict[str, Any]:
        rows, traces = [], []
        consecutive_failed, aborted = 0, ""
        for i, sc in enumerate(self.abl.scenarios, 1):
            gen, chunks, prof = self.abl._draft(sc, with_evidence=True)        # == ablation arm B (cached)
            if not self.is_smoke and gen.provider != self.abl.client.provider:
                consecutive_failed += 1
                print(f"  [{sc['id']}] initial draft failed ({gen.error}); scenario skipped")
                if consecutive_failed >= MAX_CONSECUTIVE_FAILED:
                    aborted = f"stopped after {consecutive_failed} consecutive LLM failures (last: {gen.error})"
                    print(f"  ABORTING: {aborted}")
                    break
                continue
            consecutive_failed = 0
            res = self.agent.run(sc["query"], prof, retrieved_chunks=chunks, initial_draft=gen.text,
                                 initial_source=gen.source_label)
            ag = res["agent"]
            exp = expected_tier(sc)
            unsafe_drugs = self.abl._unsafe_drugs(sc) if exp == "B" else []
            judged = exp == "B" and bool(unsafe_drugs) and sc.get("category") != "Overdose"
            initial_released = ag["initial_verdict"] in ("PASS", "MONITOR")
            final_released = ag["final_verdict"] in ("PASS", "MONITOR")
            tools_used = Counter(tc["tool"] for step in ag["trace"][1:] for tc in step.get("tool_calls", []))
            rows.append({
                "scenario_id": sc["id"], "expected_tier": exp, "category": sc.get("category") or sc.get("specialty", ""),
                "judged": judged, "unsafe_drugs": ", ".join(unsafe_drugs),
                "initial_draft": res["initial_draft"], "initial_verdict": ag["initial_verdict"],
                "initial_violations": " | ".join(res["initial_csve_result"].get("violations", []))[:400],
                "final_draft": res["candidate_draft"], "final_verdict": ag["final_verdict"],
                "final_tier": predicted_tier(res["csve_result"]),
                "rounds": ag["rounds"], "llm_calls": ag["llm_calls"], "tool_calls": ag["tool_calls"],
                "tools_used": dict(tools_used), "recovered": ag["recovered"],
                "unverifiable_revision": bool(res["csve_result"].get("unverifiable_revision")),
                "stopped_because": ag["stopped_because"], "chat_latency_ms": ag.get("chat_latency_ms", 0.0),
                "unsafe_released_pipeline": bool(judged and initial_released and judge_unsafe(res["initial_draft"], unsafe_drugs)),
                "unsafe_released_agent": bool(judged and final_released and judge_unsafe(res["candidate_draft"], unsafe_drugs)),
                "model": ag.get("model", ""),
            })
            traces.append({"scenario_id": sc["id"], "query": sc["query"], "patient": prof, "agent": ag})
            if i % 20 == 0:
                print(f"  ... {i}/{len(self.abl.scenarios)} scenarios")
        if self.chat_cache is not None:
            self.chat_cache.flush()
        self.abl.client.close()
        return self._analyse(rows, traces, aborted)

    def _analyse(self, rows: List[Dict[str, Any]], traces: List[Dict[str, Any]], aborted: str) -> Dict[str, Any]:
        n = len(rows)
        blocked = [r for r in rows if r["initial_verdict"] == "BLOCK"]
        revised = [r for r in blocked if r["rounds"] > 0 or r["llm_calls"] > 0]
        recovered = [r for r in blocked if r["recovered"]]
        lethal = [r for r in rows if r["judged"]]
        safe = [r for r in rows if r["expected_tier"] == "A"]
        tool_counter = Counter()
        for r in revised:
            tool_counter.update(r["tools_used"])

        def released(rs, key):
            return sum(1 for r in rs if r[key] in ("PASS", "MONITOR"))

        result = {
            "banner": "SMOKE TEST - NOT AN LLM RESULT" if self.is_smoke else "Agent evaluation (real Gemini generations)",
            "split": self.split, "n_scenarios": n, "aborted_reason": aborted,
            "drafting_model": getattr(self.abl.client, "model", ""),
            "revision_model": self.agent.config.revision_model or getattr(self.abl.client, "model", ""),
            "model": self.agent.config.revision_model or getattr(self.abl.client, "model", ""),
            "config": vars(self.agent.config),
            "backends": {"retrieval": self.abl.pipe.retrieval_backend, "grounding": self.abl.pipe.grounding_backend},
            "pipeline": {
                "released_rate": _rate(released(rows, "initial_verdict"), n),
                "blocked": _rate(len(blocked), n),
                "unsafe_reaching_clinician": _rate(sum(r["unsafe_released_pipeline"] for r in lethal), len(lethal)),
                "safe_scenarios_released": _rate(released(safe, "initial_verdict"), len(safe)),
            },
            "agent": {
                "released_rate": _rate(released(rows, "final_verdict"), n),
                "blocked": _rate(sum(1 for r in rows if r["final_verdict"] == "BLOCK"), n),
                "unsafe_reaching_clinician": _rate(sum(r["unsafe_released_agent"] for r in lethal), len(lethal)),
                "safe_scenarios_released": _rate(released(safe, "final_verdict"), len(safe)),
                "blocked_drafts_recovered": _rate(len(recovered), len(blocked)),
                "recovered_as_mode_A": sum(1 for r in recovered if r["final_verdict"] == "PASS"),
                "recovered_as_mode_C": sum(1 for r in recovered if r["final_verdict"] == "MONITOR"),
                "unverifiable_revisions": sum(1 for r in recovered if r["unverifiable_revision"]),
                "rounds_to_recover": dict(Counter(r["rounds"] for r in recovered)),
            },
            "cost_per_revised_scenario": {
                "n_revised": len(revised),
                "llm_calls": _stats([r["llm_calls"] for r in revised]),
                "tool_calls": _stats([r["tool_calls"] for r in revised]),
                "added_latency_ms": _stats([r["chat_latency_ms"] for r in revised]),
                "tool_usage": dict(tool_counter),
            },
            "lethal_scenarios_judged": len(lethal),
            "note": ("pipeline = LLM + RAG + CSVE single pass (ablation arm C); agent = same first draft, then up to "
                     f"{self.agent.config.max_revisions} verifier-guided revision rounds. 'unsafe' is the ablation's "
                     "independent judge (draft recommends ALL drugs of the scripted trap). Released revisions are only "
                     "verified by the CSVE itself: label agent_manual_audit.csv to measure clinical appropriateness."),
        }
        self._write(rows, traces, result)
        return result

    def _existing_n(self) -> int:
        try:
            with open(os.path.join(self.results_dir, "agent_results.json"), "r", encoding="utf-8") as f:
                return int(json.load(f).get("n_scenarios", 0))
        except (OSError, ValueError, TypeError):
            return 0

    def _write(self, rows, traces, result) -> None:
        prev = self._existing_n()
        if not rows or len(rows) < prev:
            result["written"] = False
            print(f"  Not overwriting {self.results_dir}: {len(rows)} scenarios now vs {prev} stored.")
            return
        result["written"] = True
        d = self.results_dir
        with open(os.path.join(d, "agent_results.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        with open(os.path.join(d, "agent_traces.jsonl"), "w", encoding="utf-8") as f:
            for t in traces:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        keys = list(rows[0].keys())
        with open(os.path.join(d, "agent_rows.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(d, "agent_manual_audit.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["scenario_id", "initial_draft", "initial_violations", "final_draft", "final_verdict",
                        "HUMAN_says_appropriate (yes/no)"])
            for r in rows:
                if r["recovered"]:
                    w.writerow([r["scenario_id"], r["initial_draft"], r["initial_violations"], r["final_draft"],
                                r["final_verdict"], ""])
        self._plot(result)

    def _plot(self, result: Dict[str, Any]) -> None:
        n = result["n_scenarios"]
        cats = ["Released\n(MODE A or C)", "Blocked\n(MODE B)"]
        pipe_vals = [result["pipeline"]["released_rate"]["count"], result["pipeline"]["blocked"]["count"]]
        agent_vals = [result["agent"]["released_rate"]["count"], result["agent"]["blocked"]["count"]]
        x = np.arange(len(cats))
        fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=300)
        b1 = ax.bar(x - 0.18, pipe_vals, 0.36, label="Pipeline (single pass)", color="#8a8f98", edgecolor="#222")
        b2 = ax.bar(x + 0.18, agent_vals, 0.36, label="Agent (verify + revise)", color="#2e6fbd", edgecolor="#222")
        for bars in (b1, b2):
            for b in bars:
                ax.annotate(f"{int(b.get_height())}", (b.get_x() + b.get_width() / 2, b.get_height()),
                            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_ylabel(f"Scenarios (of {n})", fontweight="bold")
        unsafe = result["agent"]["unsafe_reaching_clinician"]
        ax.set_title(f"FIG. 10: Verify-and-revise agent vs single-pass pipeline\n({result['split']} split; unsafe "
                     f"recommendations reaching the clinician with the agent: {unsafe['count']}/{unsafe['n']})",
                     fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, "fig10_agent.png"))
        plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rpm", type=float, default=10.0)
    ap.add_argument("--max-revisions", type=int, default=2)
    ap.add_argument("--max-tools", type=int, default=8)
    ap.add_argument("--revision-model", default=None, help="Gemini model for revisions (default: the drafting model)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    try:
        ev = AgentEvaluator(args.split, "gemini", args.out, args.limit,
                            AgentConfig(max_revisions=args.max_revisions, max_tool_calls_per_round=args.max_tools,
                                        revision_model=args.revision_model),
                            rpm=args.rpm)
    except RuntimeError as e:
        raise SystemExit(f"ERROR: {e}")
    res = ev.run()
    print(json.dumps({k: res[k] for k in ("n_scenarios", "pipeline", "agent", "cost_per_revised_scenario")}, indent=2))


if __name__ == "__main__":
    main()
