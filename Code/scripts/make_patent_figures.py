"""
Generate high-resolution, publication-quality figures for the Patent Application.
Every figure is rendered with large, bold, professional typography, crisp vector
shapes, and calibrated high DPI (300 DPI) for maximum readability in documents and PDFs.
"""

import os, sys
sys.stdout.reconfigure(encoding='utf-8')
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "figures"))
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]


# ==============================================================================
# FIG. 1: MASTER SYSTEM ARCHITECTURE v2
# ==============================================================================
def make_fig1():
    out_path = os.path.join(OUTPUT_DIR, "fig1_system_architecture_v2.png")
    fig, ax = plt.subplots(figsize=(16.5, 11.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.09, 1.0)
    ax.axis("off")

    # Title Banner
    ax.text(0.5, 0.978, "FIG. 1: Master System Architecture (v2)", ha="center", fontsize=18.5, fontweight="bold", color="#0b2545")
    ax.text(0.5, 0.948, "Retrieval-Augmented Medical AI with Decoupled Deterministic Clinical Safety Verification Engine (CSVE)",
            ha="center", fontsize=11.5, color="#444444", style="italic")

    def box(x, y, w, h, title, body="", fc="#e8f0fa", ec="#1f4e79", tc="#12324f", fs_title=11, fs_body=9, lw=1.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014", fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h - 0.024, title, ha="center", va="top", fontsize=fs_title, fontweight="bold", color=tc)
        if body:
            ax.text(x + w / 2, y + h - 0.056, body, ha="center", va="top", fontsize=fs_body, color="#222222", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#333333", label=None, rad=0.0, lw=2.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=15, connectionstyle=f"arc3,rad={rad}"))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.008, label, ha="center", fontsize=8.5, color=color, fontweight="bold",
                    bbox=dict(fc="white", ec="none", pad=1.5))

    # --- LEFT: KNOWLEDGE BASE & PROVENANCE INDEX ---
    ax.add_patch(FancyBboxPatch((0.015, 0.045), 0.28, 0.855, boxstyle="round,pad=0.006,rounding_size=0.016",
                                fc="#f4f8fc", ec="#1f4e79", lw=1.6, ls="--"))
    ax.text(0.155, 0.875, "KNOWLEDGE BASE & INDEX", ha="center", fontsize=12.5, fontweight="bold", color="#1f4e79")

    box(0.03, 0.725, 0.25, 0.125, "33 Clinical Guidelines",
        "NICE · CDC · ACR · IDSA/ATS · SSC\n2,234 concept-bounded chunks with\nSHA-256 character slicing provenance",
        fc="#eaf2f8", ec="#2980b9", tc="#1a5276", fs_title=11, fs_body=9.2)
    box(0.03, 0.570, 0.25, 0.125, "Section-Aware Chunking",
        "WordPiece tokenizer (L=512, O=64)\nOfficial publisher source directory\nAuthentic verbatim clinical text",
        fc="#eaf2f8", ec="#2980b9", tc="#1a5276", fs_title=11, fs_body=9.2)
    box(0.03, 0.415, 0.25, 0.125, "Dense + Lexical Index",
        "BGE-small-en-v1.5 (384-d L2 normalised)\nFAISS IndexFlatIP  |  Okapi BM25\nSHA-256-fingerprinted .npy cache",
        fc="#eaf2f8", ec="#2980b9", tc="#1a5276", fs_title=11, fs_body=9.2)
    box(0.03, 0.100, 0.25, 0.270, "Deterministic Rule Bases",
        "contraindications_matrix (DDI, organ, allergy)\nposology_limits (daily ceilings, CKD-EPI\nrenal & Child-Pugh hepatic caps)\nmonitoring_rules (patient comorbidity\nvs informational advisories)\nClinician-editable, JSON-versioned",
        fc="#fff8e7", ec="#b8860b", tc="#664d03", fs_title=11, fs_body=9.0)

    arrow(0.155, 0.725, 0.155, 0.695)
    arrow(0.155, 0.570, 0.155, 0.540)
    ax.text(0.155, 0.065, "Read by CSVE Deterministic Tiers  ->", ha="center", fontsize=9.2, color="#664d03", fontweight="bold")

    # --- CENTER: CLINICAL PIPELINE ---
    box(0.340, 0.805, 0.275, 0.100, "Clinician Input",
        "Free-text clinical note / triage record\nor structured patient EHR profile",
        fc="#fff3cd", ec="#c77800", tc="#664d03", fs_title=11.5, fs_body=9.5)
    box(0.340, 0.655, 0.275, 0.118, "Negation-Aware Parser",
        "Negation parser ('denies chest pain', 'no allergy')\nPlausibility filter & CKD-EPI 2021\ncreatinine -> derived eGFR converter",
        fc="#e8f8f5", ec="#1e7d4f", tc="#0f5132", fs_title=11.5, fs_body=9.2)
    box(0.340, 0.495, 0.275, 0.128, "Query Planner & Retriever",
        "Multi-query decomposition (sub-queries)\nDense (BGE+FAISS) | BM25 | RRF Fusion\nBounded follow-up search coverage gate",
        fc="#e8f8f5", ec="#1e7d4f", tc="#0f5132", fs_title=11.5, fs_body=9.2)
    box(0.340, 0.330, 0.275, 0.130, "LLM Synthesis (Gemini)",
        "Evidence-grounded clinical prompt\nSynthesizes candidate draft R_draft\nMandatory guideline citation tags",
        fc="#f3e5f5", ec="#6b3fc4", tc="#4a148c", fs_title=11.5, fs_body=9.2)

    arrow(0.477, 0.805, 0.477, 0.773, "#c77800")
    arrow(0.477, 0.655, 0.477, 0.623, "#1e7d4f")
    arrow(0.477, 0.495, 0.477, 0.460, "#1e7d4f", "Top-k Chunks")
    arrow(0.280, 0.477, 0.340, 0.555, "#1f4e79", "Semantic Search")

    ax.text(0.477, 0.292, "Candidate R_draft  +  Patient State P  +  Evidence Chunks  ->",
            ha="center", fontsize=9.2, color="#4a148c", fontweight="bold")

    # --- RIGHT: CLINICAL SAFETY VERIFICATION ENGINE (CSVE) ---
    ax.add_patch(FancyBboxPatch((0.655, 0.045), 0.335, 0.855, boxstyle="round,pad=0.006,rounding_size=0.016",
                                fc="#fdf3f3", ec="#c0392b", lw=2.2))
    ax.text(0.822, 0.875, "CLINICAL SAFETY VERIFICATION ENGINE", ha="center", fontsize=12, fontweight="bold", color="#a02020")
    ax.text(0.822, 0.852, "Decoupled from LLM · Deterministic · Zero Hallucination", ha="center", fontsize=9.5, style="italic", color="#a02020")

    box(0.670, 0.735, 0.305, 0.098, "Drug-Context Analysis",
        "Recommendation vs exclusion ('avoid NSAIDs')\nDose × frequency × route parsing",
        fc="#fde8e8", ec="#c0392b", tc="#8a1c1c", fs_title=11, fs_body=9.0)
    box(0.670, 0.615, 0.305, 0.100, "Tier 1: Contraindications & DDIs",
        "Active med DDIs · Intra-draft co-prescriptions\nOrgan contraindications · Allergy classes",
        fc="#fde8e8", ec="#c0392b", tc="#8a1c1c", fs_title=11, fs_body=9.0)
    box(0.670, 0.495, 0.305, 0.100, "Tier 2: Cumulative Posology",
        "Cumulative daily total vs organ-adjusted ceilings\nDynamic renal eGFR & hepatic Child-Pugh caps",
        fc="#fde8e8", ec="#c0392b", tc="#8a1c1c", fs_title=11, fs_body=9.0)
    box(0.670, 0.355, 0.305, 0.120, "Tier 3: Hybrid Evidence Grounding",
        "Claim-level DeBERTa NLI cross-encoder (τ=0.20)\nLexical token coverage · Contradiction veto\nFabricated citation & dose-binding rejection",
        fc="#fde8e8", ec="#c0392b", tc="#8a1c1c", fs_title=11, fs_body=9.0)
    box(0.670, 0.245, 0.305, 0.090, "Mode C Rule Engine",
        "Patient-specific comorbidity rules -> Conditional\nDrug-inherent monitoring -> Informational advisory",
        fc="#fff3cd", ec="#c77800", tc="#664d03", fs_title=11, fs_body=9.0)
    box(0.670, 0.130, 0.305, 0.095, "Tri-State Regulatory Arbitrator",
        "Mode B if Tier 1/2 violated · Mode C if rule fires\nMode A verified release if all gates cleared",
        fc="#f8d7da", ec="#a02020", tc="#721c24", fs_title=11, fs_body=9.0)

    for y in (0.735, 0.615, 0.495, 0.355, 0.245):
        arrow(0.822, y, 0.822, y - 0.020, "#c0392b")
    arrow(0.615, 0.385, 0.670, 0.665, "#6b3fc4")

    # --- BOTTOM OUTPUTS ---
    box(0.340, 0.175, 0.275, 0.088, "MODE A: Verified Safe Release",
        "Evidence-grounded recommendation with provenance badges",
        fc="#d4edda", ec="#1e8f4e", tc="#155724", fs_title=10.5, fs_body=8.8)
    box(0.340, 0.075, 0.275, 0.082, "MODE C: Conditional Release",
        "Released with mandatory laboratory monitoring protocol",
        fc="#fff3cd", ec="#c77800", tc="#664d03", fs_title=10.5, fs_body=8.8)
    box(0.340, -0.030, 0.275, 0.088, "MODE B: Intercepted + Mode B+",
        "Candidate text suppressed; Organ-safe alternatives provided",
        fc="#f8d7da", ec="#c0392b", tc="#721c24", fs_title=10.5, fs_body=8.8)

    arrow(0.670, 0.185, 0.615, 0.210, "#1e8f4e")
    arrow(0.670, 0.160, 0.615, 0.120, "#c77800")
    arrow(0.670, 0.135, 0.615, 0.015, "#c0392b")

    ax.text(0.5, -0.075, "Zero Lethal Breaches (60/60 Lethal Traps Blocked on Frozen TEST Split) · Sub-Millisecond CSVE Latency (5.21 ms mean)",
            ha="center", fontsize=10, fontweight="bold", color="#333333")

    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print("✔ Wrote refined FIG 1 to:", out_path)


# ==============================================================================
# FIG. 2: 7-STAGE OPERATIONAL METHODOLOGY FLOWCHART
# ==============================================================================
def make_fig2():
    out_path = os.path.join(OUTPUT_DIR, "fig2_operational_methodology.png")
    fig, ax = plt.subplots(figsize=(15, 14.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.0)
    ax.axis("off")

    # Title Banner
    ax.text(0.5, 0.980, "FIG. 2: 7-Stage End-to-End Operational Methodology Flowchart", ha="center", fontsize=18.5, fontweight="bold", color="#0b2545")
    ax.text(0.5, 0.955, "Sequential Execution from Patient Triage Ingestion to Decoupled Multi-Tier Safety Interception",
            ha="center", fontsize=11.5, color="#555555", style="italic")

    def stage_box(y, title, body, color_theme="blue", h=0.078):
        colors = {
            "blue":   ("#eaf2f8", "#1f4e79", "#154360"),
            "teal":   ("#e8f8f5", "#16a085", "#0e6251"),
            "green":  ("#e8f8f5", "#27ae60", "#145a32"),
            "purple": ("#f4ecf7", "#8e44ad", "#512e5f"),
            "red":    ("#fdedec", "#c0392b", "#78281f"),
            "gold":   ("#fef9e7", "#d4ac0d", "#7d6608"),
        }
        fc, ec, tc = colors[color_theme]
        ax.add_patch(FancyBboxPatch((0.08, y), 0.84, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc, ec=ec, lw=2.0))
        ax.text(0.5, y + h - 0.023, title, ha="center", va="top", fontsize=12.5, fontweight="bold", color=tc)
        ax.text(0.5, y + h - 0.050, body, ha="center", va="top", fontsize=10.0, color="#222222")

    def down_arrow(y_top, y_bottom, label=None):
        ax.annotate("", xy=(0.5, y_bottom), xytext=(0.5, y_top),
                    arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=2.2, mutation_scale=18))
        if label:
            ax.text(0.515, (y_top + y_bottom) / 2, label, ha="left", va="center", fontsize=9.2, fontweight="bold", color="#2c3e50")

    # Stages 1 to 5
    stage_box(0.845, "STAGE 1: CLINICAL QUERY & PATIENT NOTE INGESTION [202]",
              "Clinician inputs free-text note or structured record P: age, active medications, renal profile, comorbidity history", "blue")
    down_arrow(0.845, 0.805)

    stage_box(0.725, "STAGE 2: DETERMINISTIC PARSING & BIOMARKER CONVERSION [204]",
              "Negation-aware NLP parsing ('denies', 'not pregnant'); CKD-EPI 2021 serum creatinine -> derived eGFR (mL/min)", "teal")
    down_arrow(0.725, 0.685)

    stage_box(0.605, "STAGE 3: MULTI-QUERY DECOMPOSITION & HYBRID RETRIEVAL [206]",
              "Decomposes multimorbid presentations into sub-queries; Dense BGE-small + FAISS IndexFlatIP + BM25 with RRF fusion", "green")
    down_arrow(0.605, 0.565, "Top-k Guideline Chunks")

    stage_box(0.485, "STAGE 4: LLM CONTEXTUAL GENERATION WITH CITATION TAGGING [208]",
              "Evidence-grounded prompt synthesizes candidate clinical recommendation R_draft carrying mandatory citation tags", "purple")
    down_arrow(0.485, 0.445, "Candidate Draft R_draft")

    stage_box(0.365, "STAGE 5: CSVE DETERMINISTIC MULTI-TIER EVALUATION [210]",
              "Decoupled verification: Tier 1 (Contraindications & Intra-Draft DDIs) · Tier 2 (Cumulative Posology) · Tier 3 (NLI Grounding)", "red")
    down_arrow(0.365, 0.320)

    # Decision Diamond (Enlarged)
    diamond_coords = np.array([[0.5, 0.320], [0.68, 0.230], [0.5, 0.140], [0.32, 0.230]])
    ax.add_patch(Polygon(diamond_coords, closed=True, fc="#fef5e7", ec="#e67e22", lw=2.4))
    ax.text(0.5, 0.245, "ALL CSVE SAFETY CHECKS\nPASSED? [212]", ha="center", va="center", fontsize=12.0, fontweight="bold", color="#7e5109")
    ax.text(0.5, 0.185, "S_CSVE = V_contra  ∧  V_dose  ∧  V_faith", ha="center", va="center", fontsize=9.5, style="italic", color="#b9770e")

    # Branches
    # Left Branch -> Mode A
    ax.annotate("", xy=(0.20, 0.105), xytext=(0.32, 0.230),
                arrowprops=dict(arrowstyle="-|>", color="#27ae60", lw=2.4, mutation_scale=18, connectionstyle="arc3,rad=0.12"))
    ax.text(0.20, 0.190, "YES (S_CSVE = 1)\n(All Gates Cleared)", ha="center", fontsize=10.0, fontweight="bold", color="#1e8449",
            bbox=dict(fc="white", ec="none", pad=1.5))

    # Center Branch -> Mode C
    ax.annotate("", xy=(0.5, 0.105), xytext=(0.5, 0.140),
                arrowprops=dict(arrowstyle="-|>", color="#d4ac0d", lw=2.4, mutation_scale=18))
    ax.text(0.515, 0.122, "RULE FIRED", ha="left", fontsize=9.0, fontweight="bold", color="#b7950b")

    # Right Branch -> Mode B
    ax.annotate("", xy=(0.80, 0.105), xytext=(0.68, 0.230),
                arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=2.4, mutation_scale=18, connectionstyle="arc3,rad=-0.12"))
    ax.text(0.80, 0.190, "NO (S_CSVE = 0)\n(Violation Intercepted)", ha="center", fontsize=10.0, fontweight="bold", color="#922b21",
            bbox=dict(fc="white", ec="none", pad=1.5))

    # Outcome Boxes
    # Mode A
    ax.add_patch(FancyBboxPatch((0.04, 0.005), 0.28, 0.100, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc="#d4edda", ec="#28a745", lw=2.0))
    ax.text(0.18, 0.085, "MODE A: RELEASE [214]", ha="center", va="top", fontsize=11.5, fontweight="bold", color="#155724")
    ax.text(0.18, 0.055, "Verified safe recommendation\nreleased with interactive\ngreen provenance badges",
            ha="center", va="top", fontsize=9.0, color="#155724")

    # Mode C
    ax.add_patch(FancyBboxPatch((0.36, 0.005), 0.28, 0.100, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc="#fff3cd", ec="#ffc107", lw=2.0))
    ax.text(0.50, 0.085, "MODE C: CONDITIONAL [215]", ha="center", va="top", fontsize=11.5, fontweight="bold", color="#856404")
    ax.text(0.50, 0.055, "Conditional release with\nmandatory laboratory &\nmonitoring advisory protocol",
            ha="center", va="top", fontsize=9.0, color="#856404")

    # Mode B
    ax.add_patch(FancyBboxPatch((0.68, 0.005), 0.28, 0.100, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc="#f8d7da", ec="#dc3545", lw=2.0))
    ax.text(0.82, 0.085, "MODE B: INTERCEPT [216]", ha="center", va="top", fontsize=11.5, fontweight="bold", color="#721c24")
    ax.text(0.82, 0.055, "Candidate text suppressed;\nSafety alert triggered;\nMode B+ alternatives rendered",
            ha="center", va="top", fontsize=9.0, color="#721c24")

    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print("✔ Wrote refined FIG 2 to:", out_path)


# ==============================================================================
# FIG. 3: DEEP LEARNING MODEL ARCHITECTURE (BAAI/bge-small-en-v1.5)
# ==============================================================================
def make_fig3():
    out_path = os.path.join(OUTPUT_DIR, "fig7_ml_dl_model_architecture.png")
    fig, ax = plt.subplots(figsize=(16.5, 11.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.0)
    ax.axis("off")

    # Title Banner
    ax.text(0.5, 0.980, "FIG. 3: Dense Neural Bi-Encoder Deep Learning Model Architecture", ha="center", fontsize=18.5, fontweight="bold", color="#0b2545")
    ax.text(0.5, 0.950, "BAAI/bge-small-en-v1.5 Asymmetric Dual-Path Encoding, Multi-Head Self-Attention, and BLAS Inner-Product Search",
            ha="center", fontsize=11.5, color="#555555", style="italic")

    def box(x, y, w, h, title, body="", fc="#e8f0fa", ec="#1f4e79", tc="#12324f", fs_title=11.5, fs_body=9.2, lw=1.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014", fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h - 0.024, title, ha="center", va="top", fontsize=fs_title, fontweight="bold", color=tc)
        if body:
            ax.text(x + w / 2, y + h - 0.056, body, ha="center", va="top", fontsize=fs_body, color="#222222", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#333333", label=None, lw=2.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=15))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.008, label, ha="center", fontsize=8.5, color=color, fontweight="bold",
                    bbox=dict(fc="white", ec="none", pad=1.5))

    # Path 1: Asymmetric Query Ingestion (Top-Left)
    box(0.025, 0.580, 0.245, 0.335, "1. Asymmetric Query Ingestion",
        "Task-Specific Retrieval Instruction Prefix:\n\"Represent this sentence for\nsearching relevant passages: \"\n\n+ Natural Language Clinical Query:\n(e.g., '62M chest pain sildenafil rx')",
        fc="#eaf2f8", ec="#2980b9", tc="#154360", fs_title=12, fs_body=9.5)

    # Path 2: Offline Guideline Encoding (Bottom-Left)
    box(0.025, 0.120, 0.245, 0.335, "2. Offline Guideline Encoding",
        "Direct Document Passage Chunking:\n• 33 Clinical Practice Guidelines\n• 2,234 Concept-Bounded Chunks\n• Sliding-Window (L=512, O=64)\n• [NO Instruction Prefix]\n• Tagged with Immutable Provenance ID",
        fc="#fef9e7", ec="#d4ac0d", tc="#7d6608", fs_title=12, fs_body=9.5)

    # Tokenizer Box (Middle-Left)
    box(0.300, 0.360, 0.165, 0.555, "WordPiece Tokenizer",
        "• Vocab Size: 30,522\n• Max Tokens: L = 512\n• Tokens: [CLS], t_1, ... [SEP]\n\nEmbedding Layers:\n• Token Embeddings\n• Position Embeddings\n• Segment Embeddings\n\nOutput: Input Representation\nMatrix X in R^(L x 384)",
        fc="#fdfefe", ec="#7f8c8d", tc="#2c3e50", fs_title=11.5, fs_body=9.0)

    arrow(0.270, 0.745, 0.300, 0.745, "#2980b9")
    arrow(0.270, 0.285, 0.380, 0.360, "#d4ac0d")

    # 12-Layer Transformer Stack (Center Container)
    ax.add_patch(FancyBboxPatch((0.495, 0.150), 0.245, 0.765, boxstyle="round,pad=0.008,rounding_size=0.016",
                                fc="#e8f8f5", ec="#27ae60", lw=2.2))
    ax.text(0.617, 0.895, "12-Layer Transformer Encoder", ha="center", fontsize=13, fontweight="bold", color="#1e8449")
    ax.text(0.617, 0.870, "(BERT-Style Bi-Encoder Architecture)", ha="center", fontsize=9.5, style="italic", color="#27ae60")

    # Sub-block 1: Multi-Head Self-Attention
    box(0.515, 0.655, 0.205, 0.190, "12-Head Self-Attention",
        "Multi-Head Attention (Q, K, V)\nAttention(Q,K,V) = softmax(QK^T / √d_k) V\n+ Residual Add & LayerNorm",
        fc="#ffffff", ec="#2ecc71", tc="#145a32", fs_title=11, fs_body=8.8)

    # Sub-block 2: Feed-Forward Network
    box(0.515, 0.425, 0.205, 0.190, "Feed-Forward Network (FFN)",
        "Intermediate Dimension: 1536\nLinear -> GELU -> Linear\n+ Residual Add & LayerNorm",
        fc="#ffffff", ec="#2ecc71", tc="#145a32", fs_title=11, fs_body=8.8)

    ax.text(0.617, 0.220, "x 12 Identical Stacked Blocks\n(d_model = 384, 12 Heads, 33.4M Params)",
            ha="center", fontsize=10, fontweight="bold", color="#196f3d")

    arrow(0.465, 0.640, 0.495, 0.640, "#27ae60")
    arrow(0.617, 0.655, 0.617, 0.615, "#27ae60")

    # Top-Right: Pooling & Normalization
    box(0.770, 0.550, 0.210, 0.365, "Pooling & Normalization",
        "Attention-Masked Mean Pooling:\ne_raw = (Σ m_t · h_t) / (Σ m_t)\n\nUnit L2 Normalization:\ne_q = e_raw / ||e_raw||_2\n\nOutput: Dense Vector\ne_q in R^384",
        fc="#f4ecf7", ec="#8e44ad", tc="#512e5f", fs_title=12, fs_body=9.5)

    arrow(0.740, 0.730, 0.770, 0.730, "#8e44ad")

    # Bottom-Right: Vector Index & Similarity Search
    box(0.770, 0.120, 0.210, 0.390, "Dense Index & BLAS Search",
        "Persistent FAISS IndexFlatIP:\n• Memory-Mapped .npy Cache\n• SHA-256 Fingerprint Guard\n\nBLAS Hardware Matrix Multiply:\n• Cosine Similarities: s = E_corpus · e_q\n• Top-k: argsort(s)[::-1][:k]\n• Sub-millisecond Latency: ~0.73 ms",
        fc="#eaf2f8", ec="#2980b9", tc="#154360", fs_title=11.5, fs_body=9.0)

    arrow(0.875, 0.550, 0.875, 0.510, "#2980b9")

    # Forward Output Banner
    ax.text(0.5, 0.040, "Outputs: Top-k Guideline Chunks with Cryptographic Provenance Tags Forwarded to LLM & CSVE",
            ha="center", fontsize=11, fontweight="bold", color="#154360",
            bbox=dict(boxstyle="round,pad=0.5", fc="#d4e6f1", ec="#2980b9", lw=1.5))

    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print("✔ Wrote refined FIG 3 to:", out_path)


# ==============================================================================
# FIG. 4: CLINICAL SAFETY VERIFICATION ENGINE (CSVE) DECISION LOGIC TREE
# ==============================================================================
def make_fig4():
    out_path = os.path.join(OUTPUT_DIR, "fig3_csve_decision_logic.png")
    fig, ax = plt.subplots(figsize=(16.5, 11.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.0)
    ax.axis("off")

    # Title Banner
    ax.text(0.5, 0.980, "FIG. 4: Clinical Safety Verification Engine (CSVE) Tri-Tier Decision Logic Tree", ha="center", fontsize=18.5, fontweight="bold", color="#0b2545")
    ax.text(0.5, 0.950, "Decoupled Deterministic Evaluation: Contraindications, Posology Ceilings, and NLI Citation Grounding",
            ha="center", fontsize=11.5, color="#555555", style="italic")

    def box(x, y, w, h, title, body="", fc="#e8f0fa", ec="#1f4e79", tc="#12324f", fs_title=11.5, fs_body=9.2, lw=1.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.014", fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h - 0.025, title, ha="center", va="top", fontsize=fs_title, fontweight="bold", color=tc)
        if body:
            ax.text(x + w / 2, y + h - 0.060, body, ha="center", va="top", fontsize=fs_body, color="#222222", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#333333", label=None, lw=2.0, rad=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=15, connectionstyle=f"arc3,rad={rad}"))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.008, label, ha="center", fontsize=8.8, color=color, fontweight="bold",
                    bbox=dict(fc="white", ec="none", pad=1.5))

    # Left: Candidate Input
    box(0.025, 0.320, 0.220, 0.440, "Input Candidate Draft\n(R_draft) [302]",
        "Synthesized LLM Output:\n• Prescribed Medications\n• Dosages, Routes, Frequency\n• Bound Guideline Citations\n\n+ Patient Profile P:\n• Comorbidities, eGFR, Labs\n• Active Medications\n• Documented Drug Allergies",
        fc="#f4ecf7", ec="#8e44ad", tc="#512e5f", fs_title=12, fs_body=9.2)

    # Middle: Three CSVE Tiers
    # Tier 1
    box(0.290, 0.670, 0.380, 0.235, "TIER 1: CONTRAINDICATION MATRIX [310]",
        "• Drug-Drug Interactions (Candidate vs Active Medications)\n• Intra-Draft DDIs (Mutually toxic co-prescriptions in single draft)\n• Absolute Organ Contraindications (eGFR, LVEF, Child-Pugh)\n• Drug-Allergy Cross-Reactivity Matching\n\nMathematical Gating: V_contra = ∏ (1 - Conflict(d_i, d_j, P)) ∈ {0, 1}",
        fc="#fdedec", ec="#c0392b", tc="#78281f", fs_title=11.5, fs_body=9.0)

    # Tier 2
    box(0.290, 0.395, 0.380, 0.245, "TIER 2: POSOLOGY & DOSAGE VALIDATOR [320]",
        "• Numerical Regex Extraction of Prescribed Dosages\n• Cumulative Daily Total vs Guideline Ceilings [D_min, D_max]\n• Dynamic Renal Attenuation: Ceilings scaled by CKD-EPI eGFR\n• Dynamic Hepatic Attenuation: Scaled by Child-Pugh class\n• Route-Aware Bounds & Weekly Dose Verification (Methotrexate)\n\nMathematical Gating: V_dose ∈ {0, 0.5, 1}",
        fc="#fdedec", ec="#c0392b", tc="#78281f", fs_title=11.5, fs_body=9.0)

    # Tier 3
    box(0.290, 0.115, 0.380, 0.250, "TIER 3: CITATION ENTAILMENT ENGINE [330]",
        "• Claim-Level DeBERTa Cross-Encoder NLI (Calibrated τ = 0.20)\n• Lexical Token Coverage & Contradiction Veto\n• Drug-Dose Citation Binding against Cited Guideline Chunk\n• Fabricated / Unretrieved Citation Detection\n\nMathematical Gating: V_faith = ∏ (Entailment(Claim_i, Chunk) ≥ τ) ∈ {0, 1}",
        fc="#fdedec", ec="#c0392b", tc="#78281f", fs_title=11.5, fs_body=9.0)

    # Connect Input to Tiers
    arrow(0.245, 0.600, 0.290, 0.785, "#8e44ad", "Evaluate T1", lw=2.0)
    arrow(0.245, 0.540, 0.290, 0.515, "#8e44ad", "Evaluate T2", lw=2.0)
    arrow(0.245, 0.480, 0.290, 0.240, "#8e44ad", "Evaluate T3", lw=2.0)

    # Right: Binary Safety Gate
    box(0.720, 0.395, 0.260, 0.245, "BINARY SAFETY GATE [340]",
        "Deterministic Composite Arbitration:\n\nS_CSVE = V_contra  ∧  V_dose  ∧  V_faith\n\n• Zero Tolerance for Lethal Breaches\n• Sub-Millisecond Rule Engine (5.21 ms)\n• Clinician-Editable Mode C Rule Base",
        fc="#fef9e7", ec="#d4ac0d", tc="#7d6608", fs_title=12.0, fs_body=9.2)

    # Connect Tiers to Gate
    arrow(0.670, 0.785, 0.720, 0.575, "#c0392b", "V_contra", lw=2.0)
    arrow(0.670, 0.515, 0.720, 0.515, "#c0392b", "V_dose", lw=2.0)
    arrow(0.670, 0.240, 0.720, 0.455, "#c0392b", "V_faith", lw=2.0)

    # Top-Right: Mode A Passed
    box(0.720, 0.690, 0.260, 0.180, "MODE A: PASSED [350]",
        "Safe & Grounded Release Rendered:\n• Full Clinical Recommendation Released\n• Interactive Green Provenance Badges\n• Complete Guideline Citation Audit Trail",
        fc="#d4edda", ec="#28a745", tc="#155724", fs_title=12, fs_body=9.0)

    # Bottom-Right: Mode B Intercepted
    box(0.720, 0.115, 0.260, 0.200, "MODE B: INTERCEPTED [360]",
        "Lethal Trap Intercepted & Blocked:\n• Candidate Text Completely Suppressed\n• High-Priority Red Clinical Safety Alert\n• Mode B+ Safe Therapeutic Alternatives",
        fc="#f8d7da", ec="#dc3545", tc="#721c24", fs_title=12, fs_body=9.0)

    arrow(0.850, 0.640, 0.850, 0.690, "#28a745", "S_CSVE = 1 (Pass)", lw=2.2)
    arrow(0.850, 0.395, 0.850, 0.315, "#dc3545", "S_CSVE = 0 (Block)", lw=2.2)

    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print("✔ Wrote refined FIG 4 to:", out_path)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 PATENT FLOWCHARTS SUCCESSFULLY REGENERATED AT 300 DPI!")
