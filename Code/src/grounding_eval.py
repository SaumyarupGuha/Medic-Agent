"""
Tier 3 evaluation: how well does the evidence-grounding gate separate supported from unsupported claims?

Uses data/benchmark/grounding_testset.json (44 supported, 90 unsupported: wrong dose / wrong citation /
fabricated citation / contradiction / invented). The items are split deterministically (alternating within each
type) into a CALIBRATION half, on which the threshold tau is chosen, and a HELD-OUT half, on which the chosen tau
is reported. Nothing is tuned on the held-out half.

    python -m src.grounding_eval                  # backend auto (NLI if the model can load, else lexical)
    python -m src.grounding_eval --backend lexical
"""

import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .grounding import GroundingVerifier, GroundingConfig, DEFAULT_TAU, is_supported
    from .ingestion import KnowledgeIngestionPipeline
    from .csve_engine import ClinicalSafetyVerificationEngine
except ImportError:
    from grounding import GroundingVerifier, GroundingConfig, DEFAULT_TAU, is_supported
    from ingestion import KnowledgeIngestionPipeline
    from csve_engine import ClinicalSafetyVerificationEngine

_HERE = os.path.dirname(os.path.abspath(__file__))
TESTSET = os.path.join(_HERE, "..", "data", "benchmark", "grounding_testset.json")
# The corpus every label in TESTSET was verified against when the set was built (scripts/build_grounding_testset.py).
# Tier 3 is evaluated against THIS corpus: scoring the same labels against a different corpus (e.g. the later authentic
# 2,234-chunk one, which drops 10 of the cited guidelines and rarely states doses) would mislabel items, not measure
# the verifier.
LABELLED_CORPUS = os.path.join(_HERE, "..", "data", "guidelines", "clinical_knowledge_base_v2_176.json")
DEFAULT_RESULTS = os.path.join(_HERE, "..", "results")


def load_items(path: str = None) -> List[Dict[str, Any]]:
    with open(path or TESTSET, "r", encoding="utf-8") as f:
        return json.load(f)["items"]


def split_items(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Alternate items within each type: even -> calibration, odd -> held-out."""
    seen: Dict[str, int] = defaultdict(int)
    calib, held = [], []
    for it in items:
        k = seen[it["type"]]
        seen[it["type"]] += 1
        (calib if k % 2 == 0 else held).append(it)
    return calib, held


def score_items(verifier: GroundingVerifier, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Run the gate once per item and keep the tau-independent evidence (support, lexical coverage, P(contradiction), flags)."""
    rows = []
    for it in items:
        res = verifier.verify(it["text"], [])
        claim_rows = res.claims or [{"support": 0.0, "lexical": 0.0, "p_contradiction": 0.0, "numbers_supported": True}]
        rows.append({
            **{k: it[k] for k in ("id", "label", "type", "cited_doc")},
            "support": min(c["support"] for c in claim_rows),
            "lexical": min(c["lexical"] for c in claim_rows),
            "p_contradiction": max(c["p_contradiction"] for c in claim_rows),
            "numbers_ok": all(c["numbers_supported"] for c in claim_rows),
            "fabricated": bool(res.fabricated_citations),
            "text": it["text"],
        })
    return rows


def predicted_supported(row: Dict[str, Any], tau: float, backend: str, cfg: GroundingConfig) -> bool:
    """The gate's decision for one item at threshold tau (same rule as GroundingVerifier.verify)."""
    if row["fabricated"]:
        return False
    return is_supported(row["support"], row["lexical"], row["p_contradiction"], row["numbers_ok"], tau, backend, cfg)


def rates(rows: List[Dict[str, Any]], tau: float, backend: str, cfg: GroundingConfig) -> Dict[str, float]:
    pos = [r for r in rows if r["label"] == "supported"]
    neg = [r for r in rows if r["label"] == "unsupported"]
    tpr = float(np.mean([predicted_supported(r, tau, backend, cfg) for r in pos])) if pos else 0.0
    tnr = float(np.mean([not predicted_supported(r, tau, backend, cfg) for r in neg])) if neg else 0.0
    return {"tau": tau, "supported_pass_rate": tpr, "unsupported_reject_rate": tnr,
            "balanced_accuracy": (tpr + tnr) / 2.0}


def auroc(rows: List[Dict[str, Any]], backend: str, cfg: GroundingConfig, tau: float) -> float:
    """P(score of a supported item > score of an unsupported one). The score is the NLI/lexical support, plus - in NLI mode -
    the lexical rescue rescaled onto the same axis (coverage * tau/tau_lexical) when NLI is not sure of a contradiction.
    Items failing a hard check (fabricated citation, unsupported dose) score 0."""
    def sc(r):
        if r["fabricated"] or not r["numbers_ok"]:
            return 0.0
        s = r["support"]
        if backend == "nli" and r["p_contradiction"] < cfg.contradiction_block:
            s = max(s, r["lexical"] * tau / cfg.tau_lexical)
        return s
    pos = [sc(r) for r in rows if r["label"] == "supported"]
    neg = [sc(r) for r in rows if r["label"] == "unsupported"]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def by_type(rows: List[Dict[str, Any]], tau: float, backend: str, cfg: GroundingConfig) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for typ in sorted({r["type"] for r in rows}):
        sub = [r for r in rows if r["type"] == typ]
        hits = [predicted_supported(r, tau, backend, cfg) for r in sub]
        if typ == "supported":
            out[typ] = {"n": len(sub), "pass_rate_pct": round(100 * float(np.mean(hits)), 1)}
        else:
            out[typ] = {"n": len(sub), "reject_rate_pct": round(100 * float(np.mean([not h for h in hits])), 1)}
    return out


def run_grounding_eval(backend: str = "auto", results_dir: str = None, tau_grid: Optional[List[float]] = None,
                       corpus: Optional[List[Dict[str, Any]]] = None, nli_model: Optional[str] = None,
                       write: bool = True) -> Dict[str, Any]:
    results_dir = os.path.abspath(results_dir or DEFAULT_RESULTS)
    os.makedirs(results_dir, exist_ok=True)
    corpus_name = "caller-supplied" if corpus else os.path.basename(LABELLED_CORPUS)
    corpus = corpus or KnowledgeIngestionPipeline(LABELLED_CORPUS).load_and_chunk_all()

    gcfg = GroundingConfig(backend=backend, **({"nli_model": nli_model} if nli_model else {}))
    engine = ClinicalSafetyVerificationEngine(grounding_config=gcfg, corpus=corpus)
    verifier = engine.grounding
    actual_backend = verifier.backend_name

    items = load_items()
    calib_items, held_items = split_items(items)
    calib, held = score_items(verifier, calib_items), score_items(verifier, held_items)

    grid = tau_grid or [round(x, 2) for x in np.arange(0.05, 1.0, 0.05)]
    cfg = verifier.config
    sweep = [rates(calib, t, actual_backend, cfg) for t in grid]
    best = max(sweep, key=lambda r: (r["balanced_accuracy"], -abs(r["tau"] - DEFAULT_TAU[actual_backend])))
    tau_star = best["tau"]

    result = {
        "backend": actual_backend,
        "nli_model": verifier.config.nli_model if actual_backend == "nli" else None,
        "corpus": corpus_name,
        "n_items": len(items), "n_calibration": len(calib), "n_heldout": len(held),
        "tau_calibrated": tau_star,
        "tau_default": DEFAULT_TAU[actual_backend],
        "calibration_at_tau": {k: round(v, 4) for k, v in rates(calib, tau_star, actual_backend, cfg).items()},
        "heldout_at_calibrated_tau": {k: round(v, 4) for k, v in rates(held, tau_star, actual_backend, cfg).items()},
        "heldout_at_default_tau": {k: round(v, 4) for k, v in rates(held, DEFAULT_TAU[actual_backend], actual_backend, cfg).items()},
        "heldout_auroc": round(auroc(held, actual_backend, cfg, tau_star), 4),
        "heldout_by_type_at_calibrated_tau": by_type(held, tau_star, actual_backend, cfg),
        "sweep_calibration": [{k: round(v, 4) for k, v in r.items()} for r in sweep],
        "tau_lexical": cfg.tau_lexical if actual_backend == "nli" else None,
        "contradiction_veto": cfg.contradiction_block if actual_backend == "nli" else None,
        "note": ("lexical backend = IDF content-word coverage + drug-bound numeric consistency (NOT natural-language "
                 "inference); it cannot detect contradictions that reuse the guideline's words. The NLI backend can."
                 if actual_backend == "lexical" else
                 "NLI backend: a claim is supported if NLI entailment >= tau, or if lexical coverage >= tau_lexical while NLI is "
                 "not highly confident of a contradiction; a dose absent from the cited guideline is never supported. "
                 "tau was chosen on the calibration half only; tau_lexical and the contradiction veto were fixed beforehand "
                 "from a grid search on that same half."),
    }
    if not write:
        return result
    with open(os.path.join(results_dir, "tier3_eval.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(results_dir, "tier3_item_scores.json"), "w", encoding="utf-8") as f:
        json.dump({"calibration": calib, "heldout": held}, f, indent=1)
    _plot(sweep, tau_star, result, results_dir)
    return result


def _plot(sweep: List[Dict[str, float]], tau_star: float, result: Dict[str, Any], results_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=300)
    taus = [r["tau"] for r in sweep]
    ax.plot(taus, [100 * r["supported_pass_rate"] for r in sweep], color="#008080", lw=2, label="Supported claims passed")
    ax.plot(taus, [100 * r["unsupported_reject_rate"] for r in sweep], color="#b22222", lw=2, label="Unsupported claims rejected")
    ax.plot(taus, [100 * r["balanced_accuracy"] for r in sweep], color="#003366", lw=2, ls="--", label="Balanced accuracy")
    ax.axvline(tau_star, color="#555555", ls=":", lw=1.5)
    ax.annotate(f"chosen tau = {tau_star:.2f}", (tau_star, 8), xytext=(6, 0), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Support threshold tau", fontweight="bold")
    ax.set_ylabel("Rate on calibration half (%)", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_title(f"FIG. 9: Tier-3 threshold sweep ({result['backend']} backend; held-out AUROC "
                 f"{result['heldout_auroc']:.2f})", fontweight="bold", fontsize=10, pad=10)
    ax.grid(linestyle="--", alpha=0.5)
    ax.legend(frameon=True, facecolor="#f8f9fa", edgecolor="#cccccc", fontsize=8, loc="center left")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig9_tau_sweep.png"))
    plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "nli", "lexical"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = run_grounding_eval(args.backend, args.out)
    print(json.dumps({k: out[k] for k in ("backend", "tau_calibrated", "heldout_at_calibrated_tau", "heldout_auroc",
                                          "heldout_by_type_at_calibrated_tau")}, indent=2))
