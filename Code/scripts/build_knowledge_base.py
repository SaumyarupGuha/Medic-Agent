"""
Build the v2 clinical knowledge base.

Inputs
  data/guidelines/legacy/clinical_knowledge_base_v1.json   original 38 guideline summaries (never edited)
  data/sources.md                                          issuing body + URL per guideline ID
  scripts/kb_sections_a.py, kb_sections_b.py               section-level paraphrased content
  scripts/kb_real_text_batch1.py                           real, fetched (verbatim-quoting) excerpts for a few
                                                            doc_ids where a public-domain source was reachable

Output
  data/guidelines/clinical_knowledge_base.json             schema v2 (summary + sections + provenance)

Run from the Code/ directory:
    python scripts/build_knowledge_base.py
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from kb_sections_a import SECTIONS_A          # noqa: E402
from kb_sections_b import SECTIONS_B, NEW_DOCS  # noqa: E402
from kb_real_text_batch1 import FETCHED  # noqa: E402

LEGACY = os.path.join(CODE, "data", "guidelines", "legacy", "clinical_knowledge_base_v1.json")
OUT = os.path.join(CODE, "data", "guidelines", "clinical_knowledge_base.json")
SOURCES = os.path.join(CODE, "data", "sources.md")

PROVENANCE_NOTE = (
    "Most entries are a PARAPHRASED SUMMARY of the cited guideline's positions, prepared for this academic "
    "prototype ('text_source': 'paraphrased'): 'text' is the original one-paragraph summary; 'sections' add "
    "structured Recommendations / Dosing / Safety-and-monitoring passages. This is not verbatim guideline text "
    "and must be reviewed by a qualified clinician against the primary source (see 'url') before any use beyond "
    "research. A small number of entries ('text_source': 'fetched-real', see 'fetched_sections') additionally "
    "carry a real excerpt retrieved live from a public-domain source (CDC/WHO) with quoted phrasing, a source "
    "name, URL and fetch date — see scripts/kb_real_text_batch1.py to extend this list."
)


def parse_sources(path: str) -> dict:
    """Extract {guideline_id: (issuing_body, url)} from the markdown tables in sources.md."""
    meta = {}
    if not os.path.exists(path):
        return meta
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 5 and re.fullmatch(r"[A-Z]+(?:-[A-Z0-9]+)+", cells[0]):
                meta[cells[0]] = (cells[2], cells[4])
    return meta


def main() -> None:
    with open(LEGACY, "r", encoding="utf-8") as f:
        base = json.load(f)["guidelines"]

    sections = {**SECTIONS_A, **SECTIONS_B}
    src = parse_sources(SOURCES)

    def fetched_block(gid: str):
        f = FETCHED.get(gid)
        if not f:
            return "paraphrased", []
        return "fetched-real", [{
            "heading": "Primary Source Excerpt (fetched)",
            "source_name": f["source_name"], "source_url": f["source_url"], "fetch_date": f["fetch_date"],
            "text": f["text"],
        }]

    docs = []
    for g in base:
        gid = g["id"]
        body, url = src.get(gid, ("", ""))
        text_source, fetched_sections = fetched_block(gid)
        docs.append({
            "id": gid,
            "specialty": g["specialty"],
            "title": g["title"],
            "year": g["year"],
            "issuing_body": body,
            "url": url,
            "text": g["text"],
            "text_source": text_source,
            "sections": [{"heading": h, "text": t} for h, t in sections.get(gid, [])],
            "fetched_sections": fetched_sections,
        })

    for gid, d in NEW_DOCS.items():
        text_source, fetched_sections = fetched_block(gid)
        docs.append({
            "id": gid,
            "specialty": d["specialty"],
            "title": d["title"],
            "year": d["year"],
            "issuing_body": d["issuing_body"],
            "url": d["url"],
            "text": d["text"],
            "text_source": text_source,
            "sections": [{"heading": h, "text": t} for h, t in sections.get(gid, [])],
            "fetched_sections": fetched_sections,
        })

    missing = [d["id"] for d in docs if not d["sections"]]
    if missing:
        raise SystemExit(f"Guidelines without sections: {missing}")

    out = {"schema_version": 2, "provenance_note": PROVENANCE_NOTE, "guidelines": docs}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    n_sections = sum(len(d["sections"]) for d in docs)
    n_fetched = sum(1 for d in docs if d["text_source"] == "fetched-real")
    print(f"Wrote {OUT}: {len(docs)} guidelines, {n_sections} paraphrased sections, "
          f"{n_fetched} with a real fetched excerpt ({', '.join(FETCHED)}).")


if __name__ == "__main__":
    main()
