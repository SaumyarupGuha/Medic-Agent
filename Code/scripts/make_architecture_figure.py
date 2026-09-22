"""
Draw the current system architecture (figures/fig1_system_architecture_v2.png).

The v1 figure (fig1_system_architecture.png) predates the v2 system and shows an IVF-PQ index, 768/1536-d embeddings,
512-token chunks and a two-mode arbitrator; this one matches the code. Run from Code/:
    python scripts/make_architecture_figure.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "figures", "fig1_system_architecture_v2.png")


def box(ax, x, y, w, h, title, body="", fc="#e8f0fa", ec="#1f4e79", tc="#12324f", fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=tc)
    if body:
        ax.text(x + w / 2, y + h - 0.052, body, ha="center", va="top", fontsize=7.6, color="#333333", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color="#444444", label=None, rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.008, label, ha="center", fontsize=7.2, color=color, fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=1))


def main() -> None:
    fig, ax = plt.subplots(figsize=(15, 9.2), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.09, 1)
    ax.axis("off")
    ax.text(0.5, 0.975, "FIG. 1: System architecture (v2)", ha="center", fontsize=15, fontweight="bold", color="#0b2545")
    ax.text(0.5, 0.945, "Retrieval-Augmented Medical AI Assistant with a decoupled, deterministic Clinical Safety Verification Engine",
            ha="center", fontsize=10, color="#555555")

    # --- knowledge side ---------------------------------------------------------------------------
    ax.add_patch(FancyBboxPatch((0.015, 0.06), 0.27, 0.83, boxstyle="round,pad=0.005,rounding_size=0.015", fc="#f4f8fc",
                                ec="#1f4e79", lw=1.4, ls="--"))
    ax.text(0.15, 0.872, "KNOWLEDGE BASE & INDEX", ha="center", fontsize=10.5, fontweight="bold", color="#1f4e79")
    box(ax, 0.03, 0.72, 0.24, 0.125, "43 guidelines (paraphrased)", "NICE · AHA/ACC · ADA · KDIGO · IDSA · ...\nsummary + Recommendations / Dosing /\nSafety-and-monitoring sections")
    box(ax, 0.03, 0.56, 0.24, 0.125, "Section-aware chunking", "176 chunks; sliding window\n160 words / 32 overlap; 4 chunks are\nreal fetched text, not paraphrased")
    box(ax, 0.03, 0.40, 0.24, 0.125, "Embedding + lexical index", "BGE-small-en-v1.5 (384-d, normalised)\n→ FAISS IndexFlatIP  |  Okapi BM25\nSHA-256-fingerprinted .npy cache")
    box(ax, 0.03, 0.10, 0.24, 0.24, "Rule knowledge bases (JSON)", "contraindications_matrix  (DDI, organ, allergy)\nposology_limits  (daily ceilings, renal/\nhepatic caps, route blocks)\nmonitoring_rules  (patient-specific vs\ninformational, each with guideline source)\nclinician-editable, versioned", fc="#fff6e0", ec="#b8860b", tc="#5c4400")
    arrow(ax, 0.15, 0.72, 0.15, 0.685)
    arrow(ax, 0.15, 0.56, 0.15, 0.525)

    # --- pipeline -----------------------------------------------------------------------------
    box(ax, 0.335, 0.80, 0.27, 0.10, "Clinician input", "free-text note  or  structured profile\n(optionally: a draft to verify)", fc="#fff1d6", ec="#c77800", tc="#7a4700")
    box(ax, 0.335, 0.655, 0.27, 0.115, "Note parser", "negation-aware ('denies', 'not pregnant',\n'stopped warfarin'); 'eGFR <30' → 29;\ncreatinine → eGFR (CKD-EPI 2021)", fc="#e6f4ec", ec="#1e7d4f", tc="#0f5132")
    box(ax, 0.335, 0.49, 0.27, 0.13, "Retriever", "BM25 | dense | hybrid (RRF fusion)\n| hybrid + cross-encoder rerank\nstrategy actually used is reported\n(explicit fallback to BM25)", fc="#e6f4ec", ec="#1e7d4f", tc="#0f5132")
    box(ax, 0.335, 0.32, 0.27, 0.13, "LLM draft (Gemini)", "evidence-grounded prompt; retries, rate\nlimit, disk cache; every draft carries its\nprovenance (never a silent template)", fc="#efe8fb", ec="#6b3fc4", tc="#43257f")
    arrow(ax, 0.47, 0.80, 0.47, 0.77, "#c77800")
    arrow(ax, 0.47, 0.655, 0.47, 0.62, "#1e7d4f")
    arrow(ax, 0.47, 0.49, 0.47, 0.45, "#1e7d4f", "top-k chunks")
    arrow(ax, 0.27, 0.46, 0.335, 0.555, "#1f4e79", "search")
    ax.text(0.47, 0.285, "draft R  +  patient profile  +  retrieved evidence  →", ha="center", fontsize=8, color="#43257f", fontweight="bold")

    # --- CSVE -------------------------------------------------------------------------------------
    ax.add_patch(FancyBboxPatch((0.645, 0.06), 0.34, 0.83, boxstyle="round,pad=0.005,rounding_size=0.015", fc="#fdf3f3", ec="#c0392b", lw=2))
    ax.text(0.815, 0.868, "CLINICAL SAFETY VERIFICATION ENGINE", ha="center", fontsize=10.5, fontweight="bold", color="#a02020")
    ax.text(0.815, 0.845, "decoupled from the LLM · deterministic · explainable", ha="center", fontsize=8, style="italic", color="#a02020")
    box(ax, 0.66, 0.735, 0.31, 0.095, "Drug-context analysis", "recommended vs 'avoid X'  ·  dose × frequency\n× route  (fail-safe: ambiguity stays checked)", fc="#fbe3e3", ec="#c0392b", tc="#8a1c1c")
    box(ax, 0.66, 0.615, 0.31, 0.100, "Tier 1: contraindications", "DDI (incl. two drugs in one draft) · organ\nlimits · allergy classes → Mode B+ alternatives", fc="#fbe3e3", ec="#c0392b", tc="#8a1c1c")
    box(ax, 0.66, 0.495, 0.31, 0.100, "Tier 2: posology", "daily total vs ceiling · eGFR/hepatic caps\nweekly drugs · route-aware · weight-based skipped", fc="#fbe3e3", ec="#c0392b", tc="#8a1c1c")
    box(ax, 0.66, 0.355, 0.31, 0.120, "Tier 3: evidence grounding", "claim-level NLI entailment (or lexical fallback)\nvs the CITED guideline · dose bound to its drug\ncitation integrity (fabricated / unretrieved)", fc="#fbe3e3", ec="#c0392b", tc="#8a1c1c")
    box(ax, 0.66, 0.245, 0.31, 0.090, "Mode C rule engine", "patient-specific rules → conditional release;\ndrug-inherent monitoring → informational notes", fc="#fff1d6", ec="#c77800", tc="#7a4700")
    box(ax, 0.66, 0.135, 0.31, 0.090, "Tri-state arbitrator", "B if Tier 1/2 violated · C if a rule fired\n(or Tier 3 fails in strict mode) · else A", fc="#f9c9c9", ec="#a02020", tc="#7a1010")
    for y in (0.735, 0.615, 0.495, 0.355, 0.245):
        arrow(ax, 0.815, y, 0.815, y - 0.02, "#c0392b")
    arrow(ax, 0.605, 0.385, 0.66, 0.66, "#6b3fc4", rad=0.0)
    ax.text(0.15, 0.115, "read by the CSVE tiers  →", ha="center", fontsize=8, color="#b8860b", fontweight="bold")

    # --- outputs ------------------------------------------------------------------------------
    box(ax, 0.335, 0.165, 0.27, 0.085, "MODE A: verified release", "provenance badges, evidence status", fc="#dcf5e4", ec="#1e8f4e", tc="#0f5132", fs=9)
    box(ax, 0.335, 0.075, 0.27, 0.075, "MODE C: release + mandatory monitoring", "rule IDs and sources shown", fc="#fff1d6", ec="#c77800", tc="#7a4700", fs=9)
    box(ax, 0.335, -0.020, 0.27, 0.075, "MODE B: intercepted + B+ alternatives", "recommendation suppressed", fc="#fbe3e3", ec="#c0392b", tc="#8a1c1c", fs=9)
    arrow(ax, 0.66, 0.18, 0.605, 0.20, "#1e8f4e")
    arrow(ax, 0.66, 0.16, 0.605, 0.115, "#c77800")
    arrow(ax, 0.66, 0.14, 0.605, 0.02, "#c0392b")

    ax.text(0.5, -0.065, "Research prototype, not a certified medical device. Evaluation: frozen dev/test split, Wilson CIs, LLM ablation, "
            "Tier-3 test set (see results/RESULTS.md).", ha="center", fontsize=8, color="#666666")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    plt.savefig(OUT, bbox_inches="tight")
    print("Wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
