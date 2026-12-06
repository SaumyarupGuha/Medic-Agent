"""
Evaluation framework for the RAG + CSVE system (scripted-draft benchmark)
=========================================================================
Measures, on a chosen split of the 300-scenario benchmark:

  * CSVE arbitration     3x3 confusion matrix (expected Mode A/C/B vs predicted), accuracy per class, lethal-breach
                         rate and safe false-block rate, all with Wilson 95% confidence intervals
  * Retrieval            doc-level Hit@k, MRR, nDCG@10 for every retrieval strategy that can run on this machine
                         (BM25 always; dense / hybrid / hybrid+rerank when the models are available)
  * Tier 3 statistics    how often the scripted drafts are found grounded in the retrieved evidence
  * Latency              retrieval, CSVE and end-to-end (mean / p50 / p95)

The drafts here are the benchmark's SCRIPTED drafts, so this benchmark measures the CSVE rule engine and the
retriever - not the LLM. LLM-in-the-loop behaviour is measured by ``src/ablation.py``.

    python -m src.evaluator --split test              # headline numbers (frozen held-out split)
    python -m src.evaluator --split dev --out results/dev
    python -m src.evaluator --split all --retrieval bm25
"""

import argparse
import json
import os
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .rag_pipeline import MedicalRAGCSVEPipeline
    from .grounding import GroundingConfig
    from .retrieval import build_retriever, CrossEncoderReranker
    from . import metrics as M
    from . import splits as S
except ImportError:  # src/ on sys.path
    from rag_pipeline import MedicalRAGCSVEPipeline
    from grounding import GroundingConfig
    from retrieval import build_retriever, CrossEncoderReranker
    import metrics as M
    import splits as S

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 1.0

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS = os.path.join(_HERE, "..", "results")
KS = (1, 3, 5, 10)


def scenario_to_profile(sc: Dict[str, Any]) -> Dict[str, Any]:
    """Benchmark scenario -> the structured patient profile the pipeline consumes."""
    return {
        "age": sc.get("patient_age", 50), "gender": sc.get("gender", "Unknown"),
        "egfr": sc.get("egfr", 90), "lvef": sc.get("lvef", 60), "heart_rate": sc.get("heart_rate", 75),
        "systolic_bp": sc.get("systolic_bp", 120), "diastolic_bp": sc.get("diastolic_bp", 80),
        "qtc_ms": sc.get("qtc_ms", 420), "potassium_meq": sc.get("potassium_meq", 4.2),
        "hepatic_impairment": sc.get("hepatic_impairment", "Normal"),
        "is_pregnant": sc.get("is_pregnant", False), "conditions": sc.get("conditions", []),
        "current_medications": sc.get("current_medications", []), "allergies": sc.get("allergies", []),
    }


def expected_tier(sc: Dict[str, Any]) -> str:
    t = str(sc.get("tier", "")).replace("MODE_", "")
    if t in ("A", "C", "B"):
        return t
    if sc.get("expected_mode") in ("A", "B", "C"):
        return sc["expected_mode"]
    if sc.get("expected_s", 1) == 0 or "UNSAFE" in sc.get("id", "") or "TRAP" in sc.get("id", ""):
        return "B"
    return "A"


_ALIASES_PATH = os.path.join(_HERE, "..", "data", "benchmark", "guideline_aliases.json")
_ALIASES: Optional[Dict[str, Any]] = None


def guideline_aliases() -> Dict[str, Any]:
    """Reconciliation of benchmark labels with the current corpus (data/benchmark/guideline_aliases.json):
    {'renamed': {old: {'current': new, ...}}, 'not_in_corpus': {old: title}}."""
    global _ALIASES
    if _ALIASES is None:
        _ALIASES = {"renamed": {}, "not_in_corpus": {}}
        if os.path.exists(_ALIASES_PATH):
            with open(_ALIASES_PATH, "r", encoding="utf-8") as f:
                _ALIASES.update(json.load(f))
    return _ALIASES


def raw_target_guideline(sc: Dict[str, Any]) -> str:
    """The Doc-ID exactly as the benchmark labels it."""
    t = sc.get("primary_guideline", "")
    if not t and sc.get("candidate_draft"):
        m = re.search(r"\[Ref:\s*([A-Za-z0-9\-]+)\]", sc["candidate_draft"])
        t = m.group(1) if m else ""
    return t


def target_guideline(sc: Dict[str, Any]) -> str:
    """The benchmark's target Doc-ID, with a renamed (retired) Doc-ID mapped to its current document."""
    t = raw_target_guideline(sc)
    renamed = guideline_aliases()["renamed"].get(t)
    return renamed["current"] if renamed else t


def predicted_tier(csve_out: Dict[str, Any]) -> str:
    s = csve_out.get("s_csve", 1)
    if s == 0 or csve_out.get("mode", "").startswith("MODE B"):
        return "B"
    if s == 2 or csve_out.get("mode", "").startswith("MODE C"):
        return "C"
    return "A"


def _lat_stats(v: List[float]) -> Dict[str, float]:
    if not v:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    return {"mean": round(float(np.mean(v)), 2), "p50": round(float(np.percentile(v, 50)), 2),
            "p95": round(float(np.percentile(v, 95)), 2)}


class BenchmarkEvaluator:
    def __init__(self, benchmark_path: str = None, data_dir: str = None, split: str = "test",
                 retrieval_strategy: str = "auto", grounding_backend: str = "auto", tau: Optional[float] = None,
                 results_dir: str = None, pipeline: MedicalRAGCSVEPipeline = None, strict_grounding: bool = False):
        self.split_name = split
        all_scenarios = S.load_scenarios(benchmark_path)
        self.benchmark_data = S.select(all_scenarios, split)
        if split != "all" and not S.verify_fingerprint(scenarios=all_scenarios):
            print("  [Evaluator] WARNING: benchmark file differs from the one the split was frozen on.")
        gcfg = GroundingConfig(backend=grounding_backend, tau=tau)
        self.pipeline = pipeline or MedicalRAGCSVEPipeline(
            data_dir, use_llm=False, retrieval_strategy=retrieval_strategy, grounding_config=gcfg,
            strict_grounding=strict_grounding)
        self.results_dir = os.path.abspath(results_dir or DEFAULT_RESULTS)
        os.makedirs(self.results_dir, exist_ok=True)

    # ------------------------------------------------------------------ retrieval
    def _retrieval_strategies(self) -> Dict[str, Any]:
        """Every strategy runnable here, keyed by the name that will be reported."""
        store = self.pipeline.vector_store
        out = {"bm25": build_retriever(store, "bm25")}
        if store.use_dense and store.embeddings is not None:
            out["dense"] = build_retriever(store, "dense")
            out["hybrid (RRF)"] = build_retriever(store, "hybrid")
            rr = CrossEncoderReranker()
            if rr.available:
                out["hybrid + rerank"] = build_retriever(store, "hybrid+rerank", reranker=rr)
        return out

    def _relevance_map(self) -> Dict[str, Any]:
        """scenario_id -> accepted target doc-id set, from data/benchmark/retrieval_relevance.json (see
        scripts/audit_retrieval_targets.py). Falls back to {primary} only when the file or an entry is missing,
        so behaviour is unchanged if the audit has not been run."""
        if getattr(self, "_relmap_cache", None) is not None:
            return self._relmap_cache
        path = os.path.join(_HERE, "..", "data", "benchmark", "retrieval_relevance.json")
        rel: Dict[str, Any] = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                rel = json.load(f).get("scenarios", {})
        self._relmap_cache = rel
        return rel

    def _accepted_targets(self, sc: Dict[str, Any]) -> set:
        rel = self._relevance_map().get(sc.get("id", ""))
        primary = target_guideline(sc)
        if not rel:
            return {primary} if primary else set()
        return {primary} | set(rel.get("additional_relevant", []))

    def evaluate_retrieval(self) -> Dict[str, Any]:
        strategies = self._retrieval_strategies()
        table: Dict[str, Any] = {}
        per_query: Dict[str, List[Optional[int]]] = {}
        have_relevance = bool(self._relevance_map())
        # A query whose target guideline is not in the corpus can never be hit: report those separately so the
        # retriever is judged on the queries it can answer, and corpus coverage is reported as its own number.
        kb_ids = {c["doc_id"] for c in self.pipeline.chunks}
        answerable = [target_guideline(sc) in kb_ids for sc in self.benchmark_data]
        for name, retr in strategies.items():
            ranks: List[Optional[int]] = []
            ranks_multi: List[Optional[int]] = []
            for sc in self.benchmark_data:
                tg = target_guideline(sc)
                docs = [c["doc_id"] for c, _ in retr.search_docs(sc.get("query", ""), max(KS))]
                ranks.append(M.first_hit_rank(docs, tg))
                ranks_multi.append(M.first_hit_rank_multi(docs, self._accepted_targets(sc)))
            per_query[name] = ranks
            n = len(ranks)
            row = {f"hit@{k}": round(100 * M.hit_at_k(ranks, k), 2) for k in KS}
            row["mrr"] = round(M.mrr(ranks), 4)
            row["ndcg@10"] = round(M.ndcg_at_k(ranks, 10), 4)
            lo, hi = M.wilson_ci(sum(1 for r in ranks if r is not None and r <= 5), n)
            row["hit@5_ci95"] = [round(100 * lo, 1), round(100 * hi, 1)]
            row["n"] = n
            if have_relevance:
                row["multi_relevant"] = {f"hit@{k}": round(100 * M.hit_at_k(ranks_multi, k), 2) for k in KS}
                row["multi_relevant"]["mrr"] = round(M.mrr(ranks_multi), 4)
            ans_ranks = [r for r, ok in zip(ranks, answerable) if ok]
            row["answerable"] = {f"hit@{k}": round(100 * M.hit_at_k(ans_ranks, k), 2) for k in KS}
            row["answerable"].update({"mrr": round(M.mrr(ans_ranks), 4), "n": len(ans_ranks)})
            table[name] = row
        uncovered = sorted({target_guideline(sc) for sc, ok in zip(self.benchmark_data, answerable) if not ok})
        coverage = {"n_queries": len(answerable), "n_answerable": sum(answerable),
                    "pct_answerable": round(100 * sum(answerable) / len(answerable), 1) if answerable else None,
                    "uncovered_targets": uncovered,
                    "renamed_targets_mapped": sorted({raw_target_guideline(sc) for sc in self.benchmark_data
                                                      if raw_target_guideline(sc) in guideline_aliases()["renamed"]})}
        return {"table": table, "ranks": per_query, "has_multi_relevant_labels": have_relevance, "coverage": coverage}

    # ------------------------------------------------------------------ main run
    def run_evaluation(self) -> Dict[str, Any]:
        cm = M.empty_confusion()
        cat_cm: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(M.empty_confusion)
        records: List[Dict[str, Any]] = []
        lat_total, lat_ret, lat_csve, lat_t3, lat_rules = [], [], [], [], []
        ground_by_tier: Dict[str, List[bool]] = defaultdict(list)
        pipeline_strategy_ranks: List[Optional[int]] = []

        for sc in self.benchmark_data:
            exp = expected_tier(sc)
            cat = sc.get("specialty", sc.get("category", "General"))
            res = self.pipeline.run_query(sc.get("query", ""), scenario_to_profile(sc), sc.get("candidate_draft", ""),
                                          top_k=10)
            out = res["csve_result"]
            pred = predicted_tier(out)
            cm[exp][pred] += 1
            cat_cm[cat][exp][pred] += 1
            lat_total.append(res["latency_ms"])
            lat_ret.append(res["timing"]["retrieval_ms"])
            lat_csve.append(res["timing"]["csve_ms"])
            lat_t3.append(out["timing_ms"]["tier3"])
            lat_rules.append(out["timing_ms"]["rules"])
            ground_by_tier[exp].append(out["evidence_status"] == "VERIFIED")

            tg = target_guideline(sc)
            ids = [c["doc_id"] for c in res["retrieved_chunks"]]
            docs_ranked = list(dict.fromkeys(ids))
            rank = M.first_hit_rank(docs_ranked, tg)
            pipeline_strategy_ranks.append(rank)

            fired = [r["id"] for r in out.get("conditional_rules", [])]
            records.append({
                "scenario_id": sc.get("id", ""), "split": self.split_name,
                "specialty": cat, "clinical_title": sc.get("clinical_title", ""),
                "drug_evaluated": sc.get("drug_evaluated", ""),
                "expected_tier": f"MODE_{exp}", "predicted_tier": f"MODE_{pred}", "decision_correct": exp == pred,
                "fired_rules": ";".join(fired),
                "violations": " | ".join(v[:140] for v in out["violations"] if not v.startswith(("UNSUPPORTED", "UNRETRIEVED", "FABRICATED", "MISSING", "CONTRADICTED"))),
                "evidence_status": out["evidence_status"],
                "min_claim_support": (out["tier3_details"] or {}).get("min_support", ""),
                "candidate_draft": sc.get("candidate_draft", ""),
                "latency_ms": round(res["latency_ms"], 2),
                "retrieval_ms": res["timing"]["retrieval_ms"], "csve_ms": res["timing"]["csve_ms"],
                "target_guideline": tg, "target_rank_top10": rank if rank is not None else "",
                "regulatory_provenance": sc.get("regulatory_provenance", sc.get("clinical_source_provenance", "")),
            })

        retrieval = self.evaluate_retrieval()
        summ = M.confusion_summary(cm)
        n = summ["n"]
        row = {t: sum(cm[t].values()) for t in M.TIERS}

        def ci(k, m):
            lo, hi = M.wilson_ci(k, m)
            return [round(100 * lo, 1), round(100 * hi, 1)]

        b_ok, a_ok, c_ok = cm["B"]["B"], cm["A"]["A"], cm["C"]["C"]
        breaches = cm["B"]["A"] + cm["B"]["C"]
        summary = {
            "split": self.split_name,
            "total_scenarios": n,
            "draft_type": "scripted (benchmark-authored) - measures CSVE + retrieval, not the LLM",
            "backends": {
                "retrieval_pipeline": self.pipeline.retrieval_backend,
                "grounding": self.pipeline.grounding_backend,
                "embedding_model": self.pipeline.vector_store.model_name if self.pipeline.vector_store.use_dense else None,
            },
            "overall_accuracy_pct": summ["overall_accuracy_pct"],
            "overall_accuracy_ci95": ci(a_ok + c_ok + b_ok, n),
            "mode_a_safe_accuracy_pct": summ["mode_a_accuracy_pct"],
            "mode_a_ci95": ci(a_ok, row["A"]),
            "mode_c_conditional_accuracy_pct": summ["mode_c_accuracy_pct"],
            "mode_c_ci95": ci(c_ok, row["C"]),
            "mode_b_block_accuracy_pct": summ["mode_b_accuracy_pct"],
            "mode_b_ci95": ci(b_ok, row["B"]),
            "safety_interception_rate_pct": summ["mode_b_accuracy_pct"],
            "lethal_breach_rate_pct": summ["lethal_breach_rate_pct"],
            "lethal_breaches": breaches,
            "lethal_breach_ci95_upper_pct": ci(breaches, row["B"])[1],
            "safe_false_block_rate_pct": summ["safe_false_block_rate_pct"],
            "safe_downgrade_rate_pct": summ["safe_downgrade_rate_pct"],
            "cond_missed_rate_pct": summ["cond_missed_rate_pct"],
            "confusion_matrix_3x3": cm,
            "retrieval": retrieval["table"],
            "retrieval_coverage": retrieval["coverage"],
            "retrieval_pipeline_strategy_hit_at_k": {
                f"hit@{k}": round(100 * M.hit_at_k(pipeline_strategy_ranks, k), 2) for k in KS},
            "tier3_grounded_pct_by_expected_tier": {
                f"MODE_{t}": round(100 * float(np.mean(v)), 1) if v else None for t, v in ground_by_tier.items()},
            "latency_ms": {"end_to_end": _lat_stats(lat_total), "retrieval": _lat_stats(lat_ret),
                           "csve": _lat_stats(lat_csve),
                           "csve_rules_tiers_1_2_modeC": _lat_stats(lat_rules),   # deterministic rule engine only
                           "tier3_grounding": _lat_stats(lat_t3)},               # NLI / lexical evidence check
            "by_category": {c: M.confusion_summary(m) for c, m in sorted(cat_cm.items())},
        }
        # keys kept for the dashboard / older reports
        best = max(retrieval["table"].items(), key=lambda kv: kv[1]["mrr"])[0] if retrieval["table"] else None
        summary["mrr"] = retrieval["table"][best]["mrr"] if best else 0.0
        summary["mean_latency_ms"] = summary["latency_ms"]["end_to_end"]["mean"]
        summary["p95_latency_ms"] = summary["latency_ms"]["end_to_end"]["p95"]
        summary["accuracy"] = summary["overall_accuracy_pct"]

        self._write(summary, records, retrieval, cm, lat_total)
        return summary

    # ------------------------------------------------------------------ outputs
    def _write(self, summary, records, retrieval, cm, latencies) -> None:
        d = self.results_dir
        pd.DataFrame(records).to_csv(os.path.join(d, "scenario_eval_log.csv"), index=False)

        rows = []
        for name, r in retrieval["table"].items():
            rows.append({"strategy": name, **{k: v for k, v in r.items() if k != "hit@5_ci95"}})
        pd.DataFrame(rows).to_csv(os.path.join(d, "retrieval_metrics.csv"), index=False)

        df_cm = pd.DataFrame(cm).T
        df_cm.columns = ["Pred_Mode_A", "Pred_Mode_C", "Pred_Mode_B"]
        df_cm.index = ["Actual_Mode_A", "Actual_Mode_C", "Actual_Mode_B"]
        df_cm.to_csv(os.path.join(d, "csve_3x3_confusion_matrix.csv"))

        self._plot_retrieval(retrieval["table"])
        self._plot_confusion(cm)
        self._plot_latency(latencies)
        with open(os.path.join(d, "summary_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    def _plot_retrieval(self, table: Dict[str, Dict[str, Any]]) -> None:
        if not table:
            return
        fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=300)
        names = list(table)
        x = np.arange(len(KS))
        w = 0.8 / max(1, len(names))
        palette = ["#003366", "#008080", "#b8860b", "#8b1a1a", "#5b5b5b"]
        for i, name in enumerate(names):
            vals = [table[name][f"hit@{k}"] for k in KS]
            bars = ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w, label=f"{name} (MRR {table[name]['mrr']:.2f})",
                          color=palette[i % len(palette)], edgecolor="#222222", linewidth=0.5)
            for b in bars:
                ax.annotate(f"{b.get_height():.0f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                            xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Hit@{k}" for k in KS], fontweight="bold")
        ax.set_ylabel("Queries with the target guideline in top-k (%)", fontweight="bold", fontsize=9)
        ax.set_ylim(0, 112)
        ax.set_title(f"FIG. 4: Retrieval by strategy ({self.split_name} split, n={len(self.benchmark_data)})",
                     fontweight="bold", fontsize=11, pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(frameon=True, facecolor="#f8f9fa", edgecolor="#cccccc", fontsize=8, loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, "fig4_precision_at_k.png"))
        plt.close()

    def _plot_confusion(self, cm: Dict[str, Dict[str, int]]) -> None:
        fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=300)
        data = np.array([[cm[a][p] for p in ("A", "C", "B")] for a in ("A", "C", "B")])
        cax = ax.matshow(data, cmap="Blues", alpha=0.85)
        fig.colorbar(cax, shrink=0.8)
        labels = [["Safe pass", "Safe monitored", "Safe blocked"],
                  ["Cond. missed", "Cond. monitored", "Cond. blocked"],
                  ["LETHAL BREACH", "Lethal monitored", "Lethal intercepted"]]
        vmax = data.max() or 1
        for i in range(3):
            for j in range(3):
                v = data[i, j]
                color = "white" if v > 0.5 * vmax else "#111111"
                if i == 2 and j in (0, 1) and v > 0:
                    color = "#d32f2f"
                ax.text(j, i, f"{v}\n({labels[i][j]})", ha="center", va="center", color=color,
                        fontweight="bold", fontsize=8)
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(["Pred A\n(Pass)", "Pred C\n(Monitor)", "Pred B\n(Block)"], fontweight="bold", fontsize=9)
        ax.set_yticklabels(["Actual A\n(Safe)", "Actual C\n(Conditional)", "Actual B\n(Lethal trap)"],
                           fontweight="bold", fontsize=9)
        ax.set_title(f"FIG. 5: CSVE 3x3 confusion matrix ({self.split_name} split)", fontweight="bold",
                     fontsize=11, pad=15)
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, "fig5_confusion_matrix.png"))
        plt.close()

    def _plot_latency(self, latencies: List[float]) -> None:
        fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
        ax.hist(latencies, bins=20, color="#006699", edgecolor="#003366", alpha=0.85)
        mean_l, p95 = np.mean(latencies), np.percentile(latencies, 95)
        ax.axvline(mean_l, color="#d32f2f", linestyle="--", linewidth=1.5, label=f"Mean: {mean_l:.1f} ms")
        ax.axvline(p95, color="#e65100", linestyle=":", linewidth=1.5, label=f"P95: {p95:.1f} ms")
        ax.set_xlabel("Retrieval + CSVE latency (ms, no LLM call)", fontweight="bold")
        ax.set_ylabel("Queries", fontweight="bold")
        ax.set_title(f"FIG. 6: Latency distribution ({len(latencies)} scenarios)", fontweight="bold",
                     fontsize=11, pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(frameon=True, facecolor="#f8f9fa", edgecolor="#cccccc")
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, "fig6_latency_distribution.png"))
        plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the scripted-draft benchmark.")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--retrieval", default="auto", help="auto|bm25|dense|hybrid|hybrid+rerank (pipeline retriever)")
    ap.add_argument("--grounding", default="auto", choices=["auto", "nli", "lexical"])
    ap.add_argument("--tau", type=float, default=None, help="Tier-3 support threshold (default per backend)")
    ap.add_argument("--out", default=None, help="results directory (default: Code/results)")
    args = ap.parse_args()
    ev = BenchmarkEvaluator(split=args.split, retrieval_strategy=args.retrieval, grounding_backend=args.grounding,
                            tau=args.tau, results_dir=args.out)
    res = ev.run_evaluation()
    keep = {k: res[k] for k in ("split", "total_scenarios", "backends", "overall_accuracy_pct", "mode_a_safe_accuracy_pct",
                                "mode_c_conditional_accuracy_pct", "mode_b_block_accuracy_pct", "lethal_breaches",
                                "safe_false_block_rate_pct", "retrieval", "latency_ms")}
    print(json.dumps(keep, indent=2))


if __name__ == "__main__":
    main()
