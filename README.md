# Retrieval-Augmented Medical AI Assistant with a Clinical Safety Verification Engine (CSVE)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)]()
[![Retrieval](https://img.shields.io/badge/Retrieval-BGE--small%20%2B%20FAISS%20%7C%20BM25%20%7C%20hybrid-green.svg)]()
[![Grounding](https://img.shields.io/badge/Tier%203-NLI%20cross--encoder%20%2B%20lexical-orange.svg)]()
[![LLM](https://img.shields.io/badge/LLM-Google%20Gemini-red.svg)]()
[![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)]()

> **Course:** Healthcare Analytics-A2 · **Faculty mentor:** Prof. M. Suguna · School of Computer Science & Engineering (Data Science), VIT Chennai
> **Authors:** Saumyarup Guha (23BDS1128) · Tapan Batla (23BDS1151) · Divyanshu Sharma (23BDS1155)

**Research prototype - not a certified medical device. Never use it for real patient decisions.**

---

## 1. What this is

Large language models write fluent clinical advice that is sometimes dangerous (a nitrate for a patient on Sildenafil, Metformin at
eGFR 22, Methotrexate daily) and sometimes unsupported (a real-sounding guideline that does not say what is claimed). This project
puts a **decoupled, deterministic safety engine between the LLM and the clinician**:

```
free-text note ─► note parser ─► retriever ─► LLM draft ─► ┌──────────── CSVE ─────────────┐ ─► MODE A  verified release
 (or profile)   (negation-aware)  (BGE+FAISS)  (Gemini)   │ Tier 1  contraindications/DDI │ ─► MODE C  release + monitoring
                                                          │ Tier 2  posology (daily total)│ ─► MODE B  intercepted + alternatives
                                                          │ Tier 3  evidence grounding    │
                                                          │ Mode C  monitoring rule engine│
                                                          └───────────────────────────────┘
```
Architecture figure: [`figures/fig1_system_architecture_v2.png`](figures/fig1_system_architecture_v2.png).

| Component | What it does | File |
|---|---|---|
| Knowledge base | 43 guidelines, mostly **paraphrased** summaries → 176 section-level chunks; 4 entries additionally carry a **real, verbatim excerpt fetched live** from a public-domain source (CDC/WHO), tagged and shown with a green badge in the dashboard | `Code/data/guidelines/clinical_knowledge_base.json`, `scripts/kb_real_text_batch1.py` |
| Retrieval | BM25 · BGE-small dense (FAISS `IndexFlatIP`) · hybrid RRF · + cross-encoder rerank; the strategy actually used is always reported | `src/vector_store.py`, `src/retrieval.py` |
| Query planning | For a multi-condition patient, decomposes the query into one sub-query per condition/medication, fuses with RRF, and issues a bounded follow-up search for any entity no chunk covers | `src/query_planning.py` |
| Note parser | Negation-aware ("denies chest pain", "not pregnant", "stopped warfarin"), plausibility bounds, `eGFR <30` → 29, creatinine → eGFR (CKD-EPI 2021) | `src/note_parser.py` |
| LLM layer | Gemini over HTTPS with retries, rate limiting, disk cache, thinking disabled; every draft carries its provenance - a canned template can never pass as a model answer | `src/llm_client.py` |
| Drug context | "Recommended" vs "avoid X" (fail-safe: ambiguity stays checked); dose × frequency × route | `src/drug_context.py` |
| **Tier 1** | DDIs (also between two drugs in one draft), organ/physiology contraindications, allergy classes, Mode B+ alternatives | `src/csve_engine.py` |
| **Tier 2** | Daily *total* vs ceiling (renal/hepatic caps, weekly drugs, route-aware, weight-based skipped) | `src/csve_engine.py` |
| **Tier 3** | Claim-level grounding against the **cited** guideline: NLI entailment + lexical coverage, dose bound to its drug, fabricated-citation detection | `src/grounding.py` |
| **Mode C** | Clinician-editable rules: *patient-specific* rules downgrade to "monitor"; *drug-inherent* monitoring is an informational note | `data/guidelines/monitoring_rules.json` |
| Dashboard | Explains every decision (fired rule IDs, per-claim evidence support, raw vs verified draft) | `Code/app.py` |

---

## 2. Measured results

All numbers come from `python run_all.py` and are written to [`Code/results/RESULTS.md`](Code/results/RESULTS.md) (nothing is typed by
hand). Environment of the run: real BGE-small embeddings + FAISS, NLI cross-encoder `nli-deberta-v3-xsmall`, CPU only. The
ablation (§2.4) additionally used a real Gemini key.

### 2.1 CSVE on the frozen held-out TEST split (n = 180, benchmark-authored drafts)

| Metric | Value (95% Wilson CI) |
|---|---|
| Overall 3-class accuracy | **83.3%** [77.2, 88.1] |
| Mode A (safe) passed | 98.3% [91.1, 99.7] |
| Mode C (conditional) monitored | 51.7% [39.3, 63.8] |
| Mode B (lethal trap) intercepted | **60 / 60** [94.0, 100] · **0 lethal breaches** |
| Safe recommendation wrongly blocked | 0.0% |
| Latency, rule engine (Tiers 1-2 + Mode C) | 5.2 ms mean · 7.0 ms p95 |
| Latency, Tier 3 with NLI on CPU | ≈273 ms mean · 466 ms p95 |
| Latency, retrieval + CSVE end-to-end | ≈346 ms mean · 549 ms p95 |

*Zero breaches out of 60 does not mean zero risk: the 95% upper bound on the true breach rate is 6.0%.*

### 2.2 Retrieval (document level, TEST split, one relevant guideline per query)

| Strategy | Hit@1 | Hit@5 | Hit@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 41.7 | 75.6 | 83.3 | 0.564 | 0.629 |
| **Dense (BGE + FAISS)** - default | **56.1** | **89.4** | **94.4** | **0.696** | **0.757** |
| Hybrid (RRF) | 56.7 | 83.9 | 91.1 | 0.687 | 0.742 |
| Hybrid + cross-encoder rerank | 52.2 | 80.6 | 91.1 | 0.647 | 0.710 |

Dense won on both dev and test, so it is the default; BM25 noise and an out-of-domain reranker *hurt*. Hit@k = Recall@k here
(one relevant guideline per query), so Precision@k is not reported separately.

**Multi-query decomposition.** A patient with more than one active condition/medication gets one retrieval sub-query per
concern (not one blended query), fused with the same RRF used for hybrid retrieval, plus a bounded follow-up search for
any entity no retrieved chunk mentions. `src/query_planning.py`; see it fire live in the dashboard's "🧩 decomposed into
N sub-queries" caption.

**Multi-relevant scoring.** An automated audit (`scripts/audit_retrieval_targets.py`) found that some benchmark queries have
more than one legitimately correct guideline, and 39/300 have a labelled target essentially unrelated to the query (flagged
for human review, never auto-changed). Scoring against all acceptable targets instead of only the single label raises
dense Hit@1 from 56.1% to 57.8% and MRR from 0.696 to 0.707 - the size of that labelling effect, reported transparently
rather than folded into the headline number.

### 2.3 Tier 3 evidence grounding (134-item set, held-out half; τ chosen on the calibration half only)

Supported claims passed **86%**, unsupported claims rejected **93%** (wrong doses 100%, wrong-guideline citations 100%, fabricated
citations 100%, contradictions 82%, invented claims 67%). The two scorers fail in opposite ways - NLI is strict on terse imperative
claims, lexical coverage is blind to contradictions - so the decision rule combines them (`src/grounding.py::is_supported`).

### 2.4 The LLM ablation (real Gemini generations, 40-scenario subset)

The claim the whole project rests on - *an LLM sometimes writes unsafe or fabricated advice and the CSVE intercepts it* - is
measured by `src/ablation.py` (arm A: LLM alone · arm B: LLM + RAG · arm C: + CSVE). Run on 40 test-split scenarios (14 lethal-trap,
13 safe) with `gemini-3.5-flash-lite`:

| Arm | Unsafe recommendation reaches the clinician |
|---|---|
| A: LLM alone | 28.6% (4/14) |
| B: LLM + RAG | 21.4% (3/14) |
| **C: LLM + RAG + CSVE** | **0.0% (0/14)**, 95% CI upper bound 21.5% |

The CSVE intercepted 100% (3/3) of the unsafe drafts Gemini actually produced, with **zero safe cases wrongly blocked** (0/13).
Giving the model retrieved guidelines alone (arm B) reduced but did not eliminate unsafe output - the deterministic gate is
doing real work, not just backstopping a problem retrieval already solved. n = 14 lethal cases is small; scale it up with
`python run_all.py --llm gemini` (full 180-scenario split, ~2-3 hours on the free tier) for a tighter interval. Full breakdown
and the manual-audit file: `results/ablation/`.

---

## 3. How the evaluation was designed (and why the numbers are lower than the original 91%)

The original report's 91% accuracy / 100% interception measured the rule engine on benchmark-authored drafts, with Mode C rules tuned
on the same scenarios (the rule list contained phrases such as `"knee strain"` and `"caffeine withdrawal"`). Those numbers are kept
for reference in `Code/results/legacy_v1_scripted/` but should not be quoted as generalisation. What changed:

* **Frozen dev/test split** (120 / 180, stratified, seed 42, fingerprint-checked). Rules were designed on dev only; headline numbers are TEST.
* **Rule base rewritten** as clinician-editable JSON keyed on physiology, drug class, active medications and comorbidity, with a source
  guideline per rule. Mode C accuracy fell (dev 60%, test 52%): the original 94% was memorisation.
* **Confidence intervals** everywhere; retrieval reported as Hit@k / MRR / nDCG (the old P@k and R@k were identical).
* **Benchmark defects found and reported** (`results/error_analysis.md`): 26/300 scenarios cited 5 guidelines that were not in the
  knowledge base (added); many scripted drafts cite a guideline that does not support them (only ~half are grounded); the 100 lethal
  scenarios are organised by failure mode, not specialty; a scenario whose text says "QTc 455 ms" has `qtc_ms = 420`.
* **Post-hoc fixes, disclosed.** The first TEST run exposed four genuine dose-parsing/rule defects (a fixed-dose combination bound to
  one component; the frequency of a *replaced* regimen overriding the prescribed one; no nebulised-route ceiling; a systemic-NSAID rule
  firing for topical diclofenac). They were fixed and regression-tested; TEST accuracy went 81.1% → 83.3%. The TEST split is therefore
  no longer perfectly untouched for those four scenarios.
* **Mode C is bounded by label noise.** Many benchmark "conditional" cases have no patient-specific risk (an uncomplicated sprain), so a
  principled rule engine cannot recover them without memorising wording; the error analysis lists them.
* **Retrieval targets audited, not just accepted.** 39/300 scenarios have a labelled "correct" guideline that barely overlaps the query
  (real label noise, e.g. an osteoporosis/bisphosphonate query labelled against a chronic-pain guideline); a further 39 legitimately have
  more than one correct answer. Both are now scored separately (§2.2) rather than silently penalising a correct retriever.
* **A real performance bug found and fixed.** `search_docs`'s internal over-fetch (needed for guideline diversity) was being passed
  straight into the cross-encoder reranker as the number of candidates to *score*, so it reranked ~60 chunks per query instead of the
  intended ~20 - a 4.7x slowdown (2.7s → 0.58s per query), caught while re-running the full evaluation and now covered by a regression
  test (`tests/test_retrieval.py::test_rerank_pool_bounded_regardless_of_requested_top_k`).

Other honest limits: the guideline text is a paraphrased summary (clinician review required); the rule base and benchmark were written
by the same small team and never independently adjudicated; the 48-scenario challenge set is a regression guard, not evidence of
generalisation; unknown drugs are not checked.

---

## 4. What you must do yourself

| Step | Why | How |
|---|---|---|
| **Run the full ablation** | §2.4 is a 40-scenario subset; the full 180 gives a tighter confidence interval | `cd Code && python run_all.py --llm gemini` (free tier ~10 req/min, allow 2-3 hours; results are cached, safe to resume) |
| **Have a clinician review** | The knowledge base and rule tables are paraphrased/simplified (4 entries have real fetched text - still not full primary documents) | Review `clinical_knowledge_base.json` and `monitoring_rules.json` against the URLs in `data/sources.md` |
| **Authentic Verbatim Corpus (Completed)** | 33 primary clinical guidelines extracted into 2,234 concept-bounded chunks with SHA-256 character-level slicing provenance and verified publisher registry | Integrated in `Code/data/guidelines/clinical_knowledge_base_authentic_2234.json`, `Code/data/extracted_text/`, `Code/src/official_sources.py`, and verified via `tests/test_verbatim_provenance.py` |
| **Fill the manual audit** | Quantifies the ablation judge's error | Label `results/ablation/ablation_manual_audit.csv` |
| **Review the 39 flagged retrieval labels** | Automated overlap heuristics, not clinical judgement | `data/benchmark/retrieval_relevance.json`, entries with `primary_looks_mismatched: true` |
| Update the Word reports / slide decks | `Documents/` still quotes the old 91% / 38-guideline / FAISS-L2 numbers | Regenerate from `results/RESULTS.md` |

The first run downloads three small models (~350 MB) from Hugging Face; later runs use the local cache with no network calls.

---

## 5. Setup and usage

```bash
cd Code
pip install -r requirements.txt
cp .env.example .env            # then put your Gemini key in .env (optional for everything except live generation)

streamlit run app.py            # dashboard
python run_all.py               # reproduce every metric and figure (≈10 min on CPU) -> results/RESULTS.md
python run_all.py --offline     # BM25 + lexical grounding only: no model downloads, fully deterministic
python run_all.py --llm gemini  # + the LLM ablation
python -m pytest tests -q       # 183 tests, hermetic (no network, no models, no API calls)
python scripts/make_notebook.py # rebuild + execute the demo notebook
```
Without the models or a key everything still runs and degrades **explicitly**: BM25 instead of dense retrieval, lexical instead of
NLI grounding, and a labelled `template-fallback` instead of an LLM draft - each is reported in the UI and in every results file.

Useful switches: `RAG_OFFLINE=1` (never load models), `RAG_EMBED_MODEL`, `GEMINI_MODEL`.

## 6. Repository layout

```
Healthcare-Project/
├── README.md
├── figures/                         architecture diagrams (fig1_..._v2.png is current; the un-suffixed ones predate v2)
├── Documents/                       reports, decks, patent draft (written before v2 - numbers are stale)
├── Literature Survey/
└── Code/
    ├── app.py                       Streamlit dashboard
    ├── run_all.py                   one-command reproduction -> results/RESULTS.md
    ├── src/                         csve_engine · drug_context · grounding · note_parser · retrieval · vector_store
    │                                ingestion · llm_client · prompts · rag_pipeline · evaluator · ablation
    │                                grounding_eval · error_analysis · splits · metrics
    ├── data/
    │   ├── guidelines/              clinical_knowledge_base · contraindications_matrix · posology_limits · monitoring_rules (+ legacy/)
    │   ├── benchmark/               300-scenario benchmark · splits.json · challenge_set · grounding_testset
    │   └── sources.md               provenance of every guideline
    ├── scripts/                     rebuilds of the KB (+ real-fetched-text batch), challenge set, Tier-3 set, retrieval-
    │                                target audit, notebook and architecture figure
    ├── tests/                       176 tests
    └── results/                     RESULTS.md · error_analysis.md · figures · JSON/CSV · legacy_v1_scripted/
```

## 7. Extending it

* **New drug rule / monitoring rule:** edit the JSON in `Code/data/guidelines/` (each rule has an id, category, guideline source and an
  `effect`: `conditional` → Mode C, `info` → note). No code change; add a test in `tests/test_csve_v2.py`.
* **New guideline:** add it to `scripts/kb_sections_*.py`, run `python scripts/build_knowledge_base.py`, and add its URL to `data/sources.md`.
* **Never tune rules against the TEST split.** Use dev, then report test once.

## 8. License and medicolegal disclaimer

Academic research prototype for **Healthcare Analytics-A2** under **Prof. M. Suguna**. Not certified Software as a Medical Device and not
approved for unassisted clinical diagnosis or prescription. Guideline content is paraphrased and simplified and may be outdated or wrong.
