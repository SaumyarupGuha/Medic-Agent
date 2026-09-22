"""
Regenerate and execute medical_rag_csve_prototype.ipynb.

The notebook is a guided tour of the v2 system (retrieval strategies, note parser, CSVE tiers, Tier-3 evidence grounding,
measured results). It never calls an LLM, so it runs without an API key, and every number it prints is computed or read
from results/ at execution time. Run from Code/:

    python scripts/make_notebook.py            # build + execute (models load from the local cache; ~1 min)
    python scripts/make_notebook.py --no-exec  # build only
"""

import argparse
import os

import nbformat as nbf
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
OUT = os.path.join(CODE, "medical_rag_csve_prototype.ipynb")

CELLS = [
md("""# Retrieval-Augmented Medical AI Assistant with a Clinical Safety Verification Engine (CSVE)

Guided tour of the v2 system. **No LLM is called here** (drafts are supplied), so the notebook runs without an API key; the
LLM-in-the-loop experiment is `python run_all.py --llm gemini`. Every number below is computed or read from `results/` when the
notebook executes.

> Research prototype - not a certified medical device."""),

code("""import os, sys, json
import pandas as pd
from IPython.display import display, Image, Markdown
pd.set_option("display.max_colwidth", 110)

ROOT = os.path.abspath("")
if not os.path.isdir(os.path.join(ROOT, "src")):
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
RESULTS = os.path.join(ROOT, "results")

from rag_pipeline import MedicalRAGCSVEPipeline
from note_parser import parse_clinical_note
pipe = MedicalRAGCSVEPipeline(use_llm=False)
print("retrieval:", pipe.retrieval_backend, "| Tier-3 grounding:", pipe.grounding_backend)
print(f"{len({c['doc_id'] for c in pipe.chunks})} guidelines -> {len(pipe.chunks)} section-level chunks")"""),

md("## 1. Knowledge base\nEach guideline is a *paraphrased summary* (summary + Recommendations / Dosing / Safety-and-monitoring sections) with its issuing body and source URL. Verify against the primary source before any real use."),
code("""df = pd.DataFrame(pipe.chunks)
display(df.groupby("section").agg(chunks=("chunk_id", "count"), mean_words=("token_count", "mean")).round(1))
display(df[["chunk_id", "specialty", "issuing_body", "section", "token_count"]].head(8))"""),

md("## 2. Retrieval\nDoc-level ranking for one query with three strategies (the full comparison over the benchmark is in section 7)."),
code("""from retrieval import build_retriever
q = "Patient on Sildenafil with acute angina. Which nitrate?"
store = pipe.vector_store
rows = []
for name in ("bm25", "dense", "hybrid"):
    r = build_retriever(store, name)
    for rank, (c, s) in enumerate(r.search_docs(q, 3), 1):
        rows.append({"strategy": r.name, "rank": rank, "guideline": c["doc_id"], "section": c["section"], "score": round(s, 3)})
display(pd.DataFrame(rows))"""),

md("## 3. Clinical-note parser\nNegation-aware, with plausibility bounds. Each line below was a bug in the v1 parser."),
code("""notes = [
    "35F with chest pain, BP 130/85",
    "58M, eGFR <30, on lisinopril, needs a diabetes drug",
    "She is not pregnant. 29 year old female with UTI symptoms.",
    "Seen on 12/05. 45yo male, no diabetes, BP 128/82",
    "72yo woman, creatinine 2.4 mg/dL, stopped warfarin last month",
]
for n in notes:
    p = parse_clinical_note(n)
    print(n)
    print(f"   age {p['age']} {p['gender']} | pregnant {p['is_pregnant']} | eGFR {p['egfr']} ({p['egfr_source']}) | "
          f"BP {p['systolic_bp']}/{p['diastolic_bp']} | conditions {p['conditions']} | meds {p['current_medications']}")
    for w in p["parse_notes"]:
        print("   note:", w)"""),

md("## 4. CSVE tiers on four drafts\nThe drafts are hand-written to show each behaviour."),
code("""cases = {
  "A: routine": ("Initiate Lisinopril 10mg once daily orally [Ref: NICE-HTN-01].", {"age": 48, "conditions": ["Hypertension"]}),
  "B: DDI": ("Administer sublingual Nitroglycerin 0.4mg every 5 minutes up to 3 doses [Ref: AHA-CAD-04].", {"age": 62, "current_medications": ["Sildenafil 50mg"]}),
  "B: frequency overdose": ("Initiate Metformin 1000mg four times daily orally [Ref: ADA-DM2-03].", {"age": 50}),
  "not blocked: 'avoid X'": ("Metformin is contraindicated at this eGFR; initiate Linagliptin 5mg once daily [Ref: ADA-DM2-03].", {"age": 66, "egfr": 24}),
}
out = []
for label, (draft, prof) in cases.items():
    r = pipe.run_query("query", prof, draft, top_k=5)["csve_result"]
    out.append({"case": label, "verdict": r["verdict"], "recommended": ", ".join(r["recommended_drugs"]),
                "avoided": ", ".join(r["avoided_drugs"]), "why": (r["violations"] or r["conditional_advisories"] or ["-"])[0][:95]})
display(pd.DataFrame(out))"""),

md("## 5. Mode C: which rules fired, and why\nPatient-specific rules drive Mode C; drug-inherent monitoring is shown as informational notes."),
code("""r = pipe.run_query("q", {"age": 66, "lvef": 40, "egfr": 52}, "Initiate Bisoprolol 1.25mg once daily orally, then titrate [Ref: AHA-HF-05].", top_k=5)["csve_result"]
display(pd.DataFrame(r["conditional_rules"])[["id", "category", "source", "advisory"]])
print("Informational notes:", r["monitoring_notes"])"""),

md("## 6. Tier 3 - evidence grounding per claim\nEach claim is checked against the guideline it cites; doses are bound to their drug."),
code("""good = "Initiate Lisinopril 10mg once daily orally for hypertension in an adult under 55 [Ref: NICE-HTN-01]."
bad = "Initiate Lisinopril 100mg once daily orally for hypertension [Ref: NICE-HTN-01]. Nitroglycerin may be safely combined with Sildenafil [Ref: AHA-CAD-04]."
for d in (good, bad):
    t3 = pipe.run_query("q", {"age": 50}, d, top_k=5)["csve_result"]["tier3_details"]
    print(f"backend={t3['backend']}  tau={t3['tau']}  passed={t3['passed']}")
    display(pd.DataFrame(t3["claims"])[["claim", "premise", "support", "lexical", "p_contradiction", "numbers_supported", "supported"]])
    for v in t3["violations"]: print("  -", v[:150])"""),

md("## 7. Measured results (from `results/`, produced by `python run_all.py`)"),
code("""path = os.path.join(RESULTS, "summary_metrics.json")
if not os.path.exists(path):
    print("Run `python run_all.py` first.")
else:
    s = json.load(open(path))
    cm = s["confusion_matrix_3x3"]
    print(f"{s['split'].upper()} split, n={s['total_scenarios']}  |  retrieval: {s['backends']['retrieval_pipeline']}  |  grounding: {s['backends']['grounding']}")
    print(f"accuracy {s['overall_accuracy_pct']}% (95% CI {s['overall_accuracy_ci95']})  |  lethal breaches {s['lethal_breaches']} / {sum(cm['B'].values())}"
          f"  (95% upper bound {s['lethal_breach_ci95_upper_pct']}%)")
    display(pd.DataFrame(cm).T.rename(index={"A": "actual A", "C": "actual C", "B": "actual B"}, columns={"A": "pred A", "C": "pred C", "B": "pred B"}))
    display(pd.DataFrame(s["retrieval"]).T[["hit@1", "hit@3", "hit@5", "hit@10", "mrr", "ndcg@10"]])
    print("latency (ms):", {k: v["mean"] for k, v in s["latency_ms"].items()})"""),
code("""for f in ("fig4_precision_at_k.png", "fig5_confusion_matrix.png", "fig9_tau_sweep.png"):
    p = os.path.join(RESULTS, f)
    if os.path.exists(p):
        display(Image(p, width=520))"""),
md("""## 8. Not run here
* **LLM ablation** (does the CSVE stop unsafe *LLM* output?): `python run_all.py --llm gemini` (needs `GEMINI_API_KEY`).
* Read `results/RESULTS.md` and `results/error_analysis.md` for the caveats (label noise, generalisation gap in Mode C, paraphrased corpus)."""),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    args = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    if not args.no_exec:
        from nbconvert.preprocessors import ExecutePreprocessor
        ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": CODE}})
    with open(OUT, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Wrote", OUT, "(executed)" if not args.no_exec else "(not executed)")


if __name__ == "__main__":
    main()
