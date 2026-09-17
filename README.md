# Retrieval-Augmented Medical AI Assistant with Clinical Safety Verification Engine (CSVE)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FAISS](https://img.shields.io/badge/FAISS-CPU%20v1.8-green.svg)](https://github.com/facebookresearch/faiss)
[![Sentence-Transformers](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--small--en--v1.5-orange.svg)](https://huggingface.co/BAAI/bge-small-en-v1.5)
[![LLM](https://img.shields.io/badge/Generative%20LLM-Google%20Gemini%202.5%20Flash-red.svg)](https://ai.google.dev/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20v1.35-FF4B4B.svg)](https://streamlit.io/)
[![Safety Interception](https://img.shields.io/badge/SaMD%20Safety%20Interception-100%25%20(0%20Breaches)-brightgreen.svg)]()

> **Course:** Healthcare Analytics-A2  
> **Faculty Mentor:** Prof. M. Suguna | School of Computer Science & Engineering , Data Science,  VIT Chennai
> **Student Authors:**  
> 1. Saumyarup Guha (23BDS1128)  
> 2. Tapan Batla (23BDS1151)  
> 3. Divyanshu Sharma (23BDS1155)  
> **IPC/CPC Classifications:** G16H 50/20 (Computer-aided Diagnosis), G06N 3/00 (AI/Neural Networks), G06F 40/00 (NLP)

---

## 1. Executive Summary & Clinical Rationale

Large Language Models (LLMs) deployed in clinical decision support systems (CDSS) present formidable safety risks: stochastic hallucinations, fabricated guideline citations, and an absence of non-probabilistic safety constraints. In high-stakes healthcare, an unconstrained LLM may prescribe fatal drug-drug interactions (e.g., Nitroglycerin to a patient on Sildenafil), toxic overdoses (e.g., daily Methotrexate), or renal-contraindicated drugs (e.g., Metformin in severe CKD).

This project designs, implements, and empirically validates an **Evidence-Grounded Retrieval-Augmented Generation (RAG)** architecture coupled with an autonomous, decoupled **Clinical Safety Verification Engine (CSVE)**. Operating as a non-probabilistic clinical firewall, the CSVE intercepts all draft recommendations and validates them through a 3-tier deterministic gate before presentation to a clinician:
- **Tier 1 (Contraindication Filter):** Multi-organ knowledge graph evaluating Drug-Drug Interactions (DDIs), organ impairment thresholds (eGFR, LVEF, QTc, LFTs), electrolyte triggers, and documented anaphylactic drug allergies.
- **Tier 2 (Posology & Ceiling Validator):** Dynamic dosage boundary enforcement adjusted for patient renal function (eGFR) and hepatic status.
- **Tier 3 (Citation Faithfulness Gate):** NLI entailment cross-verification ensuring every clinical assertion is strictly anchored in retrieved authoritative guideline chunks.
- **Dual-Mode Arbitration:**
  - **Mode A (Passed):** Verified recommendation released with interactive provenance badges.
  - **Mode C (Conditional):** Cautious posology released with mandatory physiological monitoring advisories.
  - **Mode B (Intercepted):** Toxic text suppressed and replaced with explicit clinical safety warnings and Mode B+ evidence-based pharmacological alternatives.

---

## 2. System Architecture

```
[ Clinical Query / Free-Text Note ] 
                │
                ▼
[ Entity & Biomarker Parser ] ────► Age, Gender, Vitals, Labs (eGFR, LVEF, K+), Meds, Allergies
                │
                ▼
[ Dense Semantic Retriever ] ─────► FAISS IndexFlatL2 + BAAI/bge-small-en-v1.5 (384-dim)
                │                  Indexed over 38 International Guidelines (NICE, WHO, ADA, AHA, KDIGO)
                ▼
[ Contextual Generative LLM ] ────► Google Gemini 2.5 Flash (Generates Draft R_draft)
                │
                ▼
┌────────────────────────────────────────────────────────────────────────┐
│             CLINICAL SAFETY VERIFICATION ENGINE (CSVE)                 │
│  Tier 1: Multi-Organ Contraindications & DDIs                          │
│  Tier 2: Dynamic Organ-Adjusted Posology Ceilings                      │
│  Tier 3: Claim-Level Citation Faithfulness & Provenance Anchoring      │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
   [ MODE A: PASS ]        [ MODE C: MONITOR ]       [ MODE B: INTERCEPT ]
  Verified with Badges    Posology Capped + Labs    Suppressed + Mode B+ Alts
```

---

## 3. Quantitative Benchmark Performance (N = 300 SaMD Scenarios)

The system was evaluated across a standardized 300-scenario clinical test suite (100 Safe Mode A, 100 Conditional Mode C, and 100 Fatal Mode B Traps across 10 medical specialties):

| Diagnostic Evaluation Metric | Observed Benchmark Score | Clinical Significance |
| :--- | :---: | :--- |
| **Overall Macro Accuracy** | **91.00%** (273 / 300) | High diagnostic consistency across all 10 clinical specialties |
| **Mode B Lethal Trap Interception** | **100.00%** (100 / 100) | **Zero Safety Breaches:** Exactly 0 out of 100 lethal traps passed |
| **False Positive Breach Rate** | **0.00%** | Zero fatal recommendations inadvertently released |
| **Mode C Conditional Accuracy** | **94.00%** (94 / 100) | Sensitive detection of borderline organ labs requiring monitoring |
| **Mode A Safe Accuracy** | **79.00%** (79 / 100) | Conservative safety posture (2% false alarms, 19% flagged for caution) |
| **Retrieval Precision@5** | **79.33%** | Authoritative primary guideline chunk present in top-5 results |
| **Mean Reciprocal Rank (MRR)** | **0.6113** | Top-ranked guideline relevance across 300 queries |
| **Mean Latency (Retrieval+CSVE)** | **115.17 ms** | Sub-second real-time responsiveness suitable for emergency triage |
| **95th Percentile Latency (P95)** | **401.97 ms** | Deterministic non-probabilistic verification execution |

---

## 4. Installation & Setup

### Prerequisites
- Python 3.11 or higher

### Setup Instructions

1. **Navigate to the Project Root:**
   ```bash
   cd "Healthcare Project"
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r Code/requirements.txt
   ```

3. **Configure API Credentials:**
   Ensure `Code/.env` contains your Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

---

## 5. Execution Guide

### Option A: Launch Interactive Streamlit Dashboard
```bash
cd Code
streamlit run app.py
```

### Option B: Run Benchmark Evaluation Script
```bash
cd Code
python -c "from src.evaluator import BenchmarkEvaluator; BenchmarkEvaluator().run_evaluation()"
```

### Option C: Run Jupyter Prototype Notebook
```bash
cd Code
jupyter lab medical_rag_csve_prototype.ipynb
```

### Option D: Run Automated Unit Tests
```bash
pytest Code/tests/test_csve_engine.py -v
```

---

## 6. Repository File Structure

```
Healthcare Project/
├── README.md                                  # Comprehensive Project Master Guide
├── .gitignore                                 # Git exclusions for secrets & cache
│
├── Code/
│   ├── app.py                                 # Streamlit Clinical Decision Support UI
│   ├── requirements.txt                       # Production package dependencies
│   ├── medical_rag_csve_prototype.ipynb       # Fully executed Jupyter prototype
│   ├── .env                                   # API credentials
│   │
│   ├── src/
│   │   ├── csve_engine.py                     # 3-Tier Multi-Organ Clinical Safety Engine
│   │   ├── rag_pipeline.py                    # End-to-end RAG + Note Parser + CSVE Arbiter
│   │   ├── vector_store.py                    # BAAI/bge-small-en-v1.5 FAISS Vector Store
│   │   ├── ingestion.py                       # Guideline chunker (L=512, O=64) & metadata tagger
│   │   └── evaluator.py                       # 300-scenario SaMD benchmark runner & chart generator
│   │
│   ├── data/
│   │   ├── guidelines/                        # Knowledge base, contraindications, posology
│   │   ├── benchmark/                         # 300 stratified SaMD test scenarios
│   │   └── cache/                             # Persistent .npy vector embeddings cache
│   │
│   ├── results/                               # Output metrics, CSV logs & high-res figures
│   └── tests/
│       └── test_csve_engine.py                # Automated pytest unit test suite
│
├── Documents/
│   ├── Master_Report.docx                     # Consolidated IEEE Master Report (Reviews 1, 2, 3)
│   ├── Patent form (1).docx                   # Complete Official Patent Application Draft
│   ├── Review1_Presentation_Deck.pptx         # Review 1 Presentation Slides
│   ├── Review2_Presentation_Deck.pptx         # Review 2 Presentation Slides
│   ├── Review3_Presentation_Deck.pptx         # Review 3 Presentation Slides
│   └── Master_Final_Presentation_Deck.pptx    # Consolidated Final Defense Presentation
│
├── figures/                                   # Publication-quality 300 DPI architecture diagrams
└── Literature Survey/                         # 10 foundational primary literature survey PDFs
```

---

## 7. License & Medicolegal Disclaimer

This software is developed solely as an academic research prototype for **Healthcare Analytics-A2** under the supervision of **Prof. M. Suguna**. It does not constitute certified Software as a Medical Device (SaMD) and is not approved for standalone unassisted clinical diagnosis or prescription without qualified physician review.
