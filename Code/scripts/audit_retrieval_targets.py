"""
Audit and relabel retrieval targets for multi-relevant Hit@k
==============================================================
The benchmark's ``primary_guideline`` field names exactly one "correct" document per scenario. Two problems
with treating that as the only acceptable answer:

  1. Some scenarios legitimately have more than one relevant guideline (a drug covered by both a disease
     guideline and a drug-class guideline) - a retriever that surfaces the "other" correct one is wrongly
     scored as wrong.
  2. A few scenarios' labelled target is topically unrelated to the query (label noise) - no retriever should
     be expected to find it, and penalising one for not doing so is measuring the benchmark, not the system.

This script computes, for every scenario:
  - relatedness of the query to its OWN labelled primary_guideline (IDF-weighted lexical overlap)
  - relatedness of the query to every OTHER guideline in the knowledge base
and writes ``data/benchmark/retrieval_relevance.json``:
    {scenario_id: {"primary": <id>, "primary_relatedness": <0..1>, "primary_looks_mismatched": bool,
                   "additional_relevant": [<id>, ...]}}

``primary`` is NEVER changed - relabelling ground truth requires clinical judgement, which this script does not
have. It only ADDS additional acceptable targets (conservative threshold) and FLAGS low-relatedness primaries
for a human to review; the evaluator then reports Hit@k both the old (single-label) way and the new
(multi-relevant) way, so the effect of this step is visible, not silently applied.

Run from Code/:  python scripts/audit_retrieval_targets.py
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "src"))

from ingestion import KnowledgeIngestionPipeline  # noqa: E402
from splits import load_scenarios  # noqa: E402
from vector_store import tokenize  # noqa: E402

OUT = os.path.join(CODE, "data", "benchmark", "retrieval_relevance.json")

# Conservative: an "additional relevant" doc must overlap the query almost as strongly as a doc that legitimately
# shares its topic (verified empirically on this corpus), and never more than the primary's own overlap.
ADDITIONAL_THRESHOLD = 0.35
MISMATCH_THRESHOLD = 0.06


def doc_text_by_id(chunks):
    out = {}
    for c in chunks:
        out.setdefault(c["doc_id"], []).append(f"{c.get('title', '')} {c.get('text', '')}")
    return {k: " ".join(v) for k, v in out.items()}


def idf_weights(doc_texts):
    df, n = {}, max(1, len(doc_texts))
    doc_tokens = {k: set(tokenize(v)) for k, v in doc_texts.items()}
    for toks in doc_tokens.values():
        for t in toks:
            df[t] = df.get(t, 0) + 1
    import math
    return {t: math.log(1.0 + n / f) for t, f in df.items()}, doc_tokens


def relatedness(query_tokens, doc_tokens, idf, default_idf):
    if not query_tokens:
        return 0.0
    q = set(query_tokens)
    total = sum(idf.get(t, default_idf) for t in q)
    hit = sum(idf.get(t, default_idf) for t in q if t in doc_tokens)
    return hit / total if total else 0.0


def target_id(sc):
    t = sc.get("primary_guideline", "")
    if not t and sc.get("candidate_draft"):
        m = re.search(r"\[Ref:\s*([A-Za-z0-9\-]+)\]", sc["candidate_draft"])
        t = m.group(1) if m else ""
    return t


def main() -> None:
    chunks = KnowledgeIngestionPipeline().load_and_chunk_all()
    doc_texts = doc_text_by_id(chunks)
    idf, doc_tokens = idf_weights(doc_texts)
    default_idf = max(idf.values()) if idf else 1.0

    scenarios = load_scenarios()
    result = {}
    mismatched, added = 0, 0
    for sc in scenarios:
        primary = target_id(sc)
        q_tokens = tokenize(sc.get("query", ""))
        if not primary or primary not in doc_tokens:
            result[sc["id"]] = {"primary": primary, "primary_relatedness": None,
                                "primary_looks_mismatched": primary not in doc_tokens, "additional_relevant": []}
            continue

        primary_rel = relatedness(q_tokens, doc_tokens[primary], idf, default_idf)
        scores = {doc: relatedness(q_tokens, toks, idf, default_idf) for doc, toks in doc_tokens.items() if doc != primary}
        additional = sorted((d for d, s in scores.items() if s >= ADDITIONAL_THRESHOLD and s <= primary_rel + 1e-6),
                            key=lambda d: -scores[d])[:2]
        mismatched_flag = primary_rel < MISMATCH_THRESHOLD
        if mismatched_flag:
            mismatched += 1
        added += len(additional)
        result[sc["id"]] = {"primary": primary, "primary_relatedness": round(primary_rel, 4),
                            "primary_looks_mismatched": mismatched_flag, "additional_relevant": additional}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"description": "Multi-relevant retrieval targets, auto-generated - see "
                                  "scripts/audit_retrieval_targets.py for method and thresholds. 'primary' is never "
                                  "changed; 'additional_relevant' only ever adds acceptable targets; "
                                  "'primary_looks_mismatched' flags scenarios for human review.",
                   "n_scenarios": len(scenarios), "n_flagged_mismatched": mismatched,
                   "n_additional_targets_added": added, "scenarios": result}, f, indent=1, ensure_ascii=False)
    print(f"Wrote {OUT}: {len(scenarios)} scenarios, {mismatched} flagged as possibly mismatched, "
          f"{added} additional acceptable targets added")

    flagged = [(sid, v) for sid, v in result.items() if v["primary_looks_mismatched"]]
    if flagged:
        print(f"\n{len(flagged)} scenarios flagged for human review (query barely overlaps its labelled target):")
        by_id = {s["id"]: s for s in scenarios}
        for sid, v in flagged[:20]:
            sc = by_id[sid]
            print(f"  {sid}: target={v['primary']} relatedness={v['primary_relatedness']} | query: {sc.get('query', '')[:90]}")


if __name__ == "__main__":
    main()
