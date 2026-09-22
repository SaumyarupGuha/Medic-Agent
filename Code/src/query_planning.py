"""
Query decomposition for multi-condition patients
==================================================
A patient with several active problems ("COPD, on Tiotropium, presenting with a new UTI") needs evidence for
each of them, but embedding the raw note as one query blends the topics and under-retrieves the ones that are
not the dominant phrase. This module turns the clinical query plus the structured patient profile (from
``note_parser`` or supplied directly) into several *focused* sub-queries — one per clinically distinct
concern — which the retriever then runs independently and fuses with Reciprocal Rank Fusion (the same
fusion already used for hybrid dense+BM25 retrieval, see ``retrieval.reciprocal_rank_fusion``).

Bounded by design: at most ``max_subqueries`` sub-queries, so latency stays proportional to how many distinct
problems the patient actually has, not unbounded.
"""

from typing import Any, Dict, List


def build_subqueries(query: str, patient_profile: Dict[str, Any] = None, max_subqueries: int = 4) -> List[str]:
    """Return 1..max_subqueries focused search queries. The first is always the original query, verbatim."""
    subqueries = [query] if query and query.strip() else []
    profile = patient_profile or {}

    seen = {q.strip().lower() for q in subqueries}

    def add(q: str) -> None:
        key = q.strip().lower()
        if q.strip() and key not in seen and len(subqueries) < max_subqueries:
            subqueries.append(q.strip())
            seen.add(key)

    for cond in profile.get("conditions", []) or []:
        add(f"clinical guideline treatment recommendation for {cond}")

    for med in profile.get("current_medications", []) or []:
        drug = med.split()[0] if med else ""  # drop the dose ("Sildenafil 50mg" -> "Sildenafil")
        if drug:
            add(f"{drug} clinical guideline dosing and contraindications")

    if not subqueries:
        subqueries = [query or ""]
    return subqueries


def entities_for_coverage(patient_profile: Dict[str, Any] = None) -> List[str]:
    """Distinct-concern entity names (conditions + drug stems) used to check retrieval coverage."""
    profile = patient_profile or {}
    ents = list(profile.get("conditions", []) or [])
    ents += [m.split()[0] for m in (profile.get("current_medications", []) or []) if m]
    # de-duplicate case-insensitively, keep original casing of the first occurrence
    seen, out = set(), []
    for e in ents:
        k = e.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(e.strip())
    return out
