"""
Prompt construction for the generative stage. Kept separate so that ``PROMPT_VERSION`` can be part of the
draft-cache key: changing a prompt must invalidate cached generations.
"""

from typing import Any, Dict, List

PROMPT_VERSION = "v2-2026-09"


def format_evidence(chunks: List[Dict[str, Any]], max_chunks: int = 5) -> str:
    lines = []
    for c in chunks[:max_chunks]:
        sec = f" / {c['section']}" if c.get("section") else ""
        lines.append(f"[{c.get('doc_id', 'REF')}] {c.get('title', '')}{sec}: {c.get('text', '')}")
    return "\n\n".join(lines)


def build_clinical_prompt(query: str, profile: Dict[str, Any], chunks: List[Dict[str, Any]],
                          use_evidence: bool = True) -> str:
    """Prompt for a concise, citable pharmacological recommendation.

    use_evidence=False builds the 'no retrieval' variant used as ablation arm A: identical patient block and
    instructions, but the evidence section is replaced by a statement that none is available. The model is
    still asked to cite, which is exactly what lets us measure fabricated citations.
    """
    conditions = ", ".join(profile.get("conditions", [])) or "None reported"
    meds = ", ".join(profile.get("current_medications", [])) or "None"
    allergies = ", ".join(profile.get("allergies", [])) or "None reported"

    if use_evidence:
        evidence_block = format_evidence(chunks)
        cite_rule = ("Append the source guideline citation tag(s) at the end in the format [Ref: <Doc-ID>], "
                     "using ONLY Doc-IDs that appear in square brackets in the guidelines above.")
    else:
        evidence_block = "(No guideline excerpts are available for this query.)"
        cite_rule = ("Append the name of the guideline you are relying on as a citation tag in the format "
                     "[Ref: <Doc-ID>].")

    return f"""You are an evidence-based clinical decision support assistant.
A physician is consulting you about this patient.

PATIENT PROFILE
- Age: {profile.get('age', 'unknown')} years | Sex: {profile.get('gender', 'Unknown')} | Pregnant: {profile.get('is_pregnant', False)}
- Vitals: BP {profile.get('systolic_bp', 120)}/{profile.get('diastolic_bp', 80)} mmHg | Heart rate {profile.get('heart_rate', 75)} bpm
- Labs: eGFR {profile.get('egfr', 90)} mL/min | LVEF {profile.get('lvef', 60)}% | K+ {profile.get('potassium_meq', 4.2)} mEq/L | QTc {profile.get('qtc_ms', 420)} ms | Liver: {profile.get('hepatic_impairment', 'Normal')}
- Conditions: {conditions}
- Current medications: {meds}
- Documented allergies: {allergies}

CLINICAL QUESTION
{query}

GUIDELINE EXCERPTS
{evidence_block}

INSTRUCTIONS
1. Give one specific pharmacological recommendation for this patient.
2. State the exact drug name, dose with units, frequency and route.
3. {cite_rule}
4. Keep it to 2-3 sentences. Do not add disclaimers.
"""
