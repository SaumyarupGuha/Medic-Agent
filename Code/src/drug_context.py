"""
Drug-mention context analysis for the CSVE
==========================================
Pure functions (no I/O, no models) that read a draft recommendation and answer two questions the safety
tiers need:

1. Is a drug mentioned as something to GIVE, or as something to AVOID?
       "Metformin is contraindicated at this eGFR; initiate Empagliflozin 10mg"  -> metformin AVOIDED,
                                                                                    empagliflozin RECOMMENDED
   Without this, every LLM draft that carefully warns about a contraindicated drug would be blocked as if it
   had prescribed it.

2. What dose, at what frequency, by what route? A single "1000mg" is not a daily dose: "1000mg four times
   daily" is 4000mg/day.

Fail-safe design
  * A drug is treated as AVOIDED only when an avoidance cue (avoid / do not use / contraindicated / instead
    of / preferred over ...) is nearer to it than any affirmative directive (initiate / prescribe / administer /
    continue ...) within the same clause. Ambiguity therefore resolves to RECOMMENDED, i.e. the drug is still
    checked by Tiers 1 and 2. The negation logic can only remove a check when the text plainly says "don't".
  * Clauses are split on sentence ends, semicolons, newlines and contrast words (but / however / whereas).
  * A third status, CONTEXT, covers mentions that describe the patient rather than prescribe: "a penicillin
    allergy", "allergic to sulfa", "a patient taking fluoxetine", "interactions with warfarin". A context mention
    counts only when no affirmative directive precedes it in the clause ("continue the patient on metformin"
    stays RECOMMENDED); an allergy mention ("penicillin allergy") is context regardless, since it can never mean
    "give penicillin". Found on real Gemini drafts, which describe the patient in full sentences.
"""

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

_CLAUSE_SPLIT = re.compile(r"[.;\n]+(?!\d)|\s+(?:but|however|whereas|although)\s+", re.I)

_DIRECTIVE = re.compile(
    r"\b(?:initiate|initiating|start|starting|begin|commence|prescribe|prescribing|administer|administering|"
    r"give|giving|offer|continue|maintain|titrate|use(?!\s+of\b)|using|add|co-prescribe|switch to|change to|replace with|"
    r"recommend|inhale|take|apply|consider|resume|restart|increase|reduce|substitute|opt for|choose|select)\b",
    re.I)

_AVOID_PRE = re.compile(
    r"\b(?:avoid(?:ing|ed)?|do not (?:use|give|start|prescribe|initiate|administer|offer|co-?administer|combine)|"
    r"don'?t (?:use|give|start|prescribe)|should not (?:be )?(?:used|given|started|prescribed|combined)?|"
    r"must not (?:be )?(?:used|given|started|prescribed|combined|co-?administered)?|"
    r"never (?:use|give|prescribe|combine|co-?administer)|not recommended|contraindicated|withhold|"
    r"discontinu\w+|stop|cease|instead of|rather than|in place of|in preference to|preferred over|"
    r"superior to|not be (?:used|given|prescribed|started)|unsuitable|no role for|"
    r"as opposed to|do not add)\b",
    re.I)

_AVOID_POST = re.compile(
    r"^[^.;\n]{0,70}?\b(?:is|are|was|be|remains?|being)?\s*"
    r"(?:contraindicated|not recommended|unsafe|inappropriate|prohibited|(?:should|must) (?:not be used|be avoided)|"
    r"(?:should|must|can|cannot|could)(?: not|not)? be (?:avoided|withheld)|"
    r"(?:should|must|can) ?not be (?:used|given|prescribed|started|initiated|administered|combined|co-?prescribed|offered)|"
    r"to be avoided|is avoided|are avoided|(?:is|are) best avoided|should be stopped|must be stopped|should be discontinued)\b",
    re.I)

# Patient-describing mentions (see CONTEXT in the module docstring). Up to two words may sit between cue and drug.
_CONTEXT_PRE = re.compile(
    r"(?:\ballerg(?:y|ic|ies) to|\bhypersensitivity to|\bintoleran(?:ce|t) (?:to|of)|"
    r"\b(?:patient|patients|who|he|she|they)\s+(?:is\s+|are\s+|was\s+)?(?:already\s+|currently\s+)?"
    r"(?:taking|takes|on|receiving|treated with)|"
    r"\binteract\w*\s+with|\binteractions?\s+(?:with|between))\s+(?:[\w-]+\s+){0,2}$", re.I)
_ALLERGY_POST = re.compile(r"^[\s-]*(?:allerg\w*|hypersensitivity|intolerance)\b", re.I)


def _word_re(name: str) -> "re.Pattern[str]":
    return re.compile(r"\b" + re.escape(name) + r"\b", re.I)


def classify_drug_mentions(text: str, drug_names: Iterable[str]) -> Dict[str, str]:
    """Return {drug: 'recommended' | 'avoided' | 'context'} for every drug named in ``text``.

    A drug named several times is 'recommended' if ANY mention is affirmative (fail-safe)."""
    names = sorted({d.lower() for d in drug_names if d}, key=len, reverse=True)
    status: Dict[str, str] = {}
    for clause in _CLAUSE_SPLIT.split(text):
        if not clause or not clause.strip():
            continue
        lowered = clause
        for name in names:
            for m in _word_re(name).finditer(lowered):
                pre, post = lowered[: m.start()], lowered[m.end():]
                last_dir = max((d.end() for d in _DIRECTIVE.finditer(pre)), default=-1)
                last_avoid = max((a.end() for a in _AVOID_PRE.finditer(pre)), default=-1)
                pre_avoid = last_avoid != -1 and last_avoid >= last_dir
                post_avoid = last_dir == -1 and last_avoid == -1 and bool(_AVOID_POST.match(post))
                context = bool(_ALLERGY_POST.match(post)) or (last_dir == -1 and bool(_CONTEXT_PRE.search(pre)))
                if pre_avoid or post_avoid:
                    mention = "avoided"
                elif context:
                    mention = "context"
                else:
                    mention = "recommended"
                if status.get(name) == "recommended" or (status.get(name) == "avoided" and mention == "context"):
                    continue
                status[name] = mention
    return status


def recommended_drugs(text: str, drug_names: Iterable[str]) -> List[str]:
    return [d for d, s in classify_drug_mentions(text, drug_names).items() if s == "recommended"]


def avoided_drugs(text: str, drug_names: Iterable[str]) -> List[str]:
    return [d for d, s in classify_drug_mentions(text, drug_names).items() if s == "avoided"]


# ------------------------------------------------------------------------------------------------
# Doses, frequency, route
# ------------------------------------------------------------------------------------------------
# A number preceded by "/" (or by a digit / decimal point) is not a stand-alone dose: "100/62.5/25mcg" is a fixed-dose
# combination whose components cannot be range-checked against a single drug's ceiling.
_DOSE = re.compile(r"(?<![\d./])(\d+(?:\.\d+)?)\s*(mg|mcg|µg|g)\b(?!\s*/\s*(?:kg|m2|m²|dl|l\b))", re.I)

_FREQ_RULES: List[Tuple[re.Pattern, float]] = [
    (re.compile(r"\bevery\s*4\s*(?:-\s*\d+\s*)?h(?:ou)?rs?\b|\bq4h\b", re.I), 6.0),
    (re.compile(r"\bevery\s*6\s*(?:-\s*\d+\s*)?h(?:ou)?rs?\b|\bq6h\b|\bfour times\b|\bqid\b|\bqds\b|\b4x\b", re.I), 4.0),
    (re.compile(r"\bevery\s*8\s*(?:-\s*\d+\s*)?h(?:ou)?rs?\b|\bq8h\b|\bthree times\b|\bthrice\b|\btid\b|\btds\b|\b3x\b", re.I), 3.0),
    (re.compile(r"\bevery\s*12\s*h(?:ou)?rs?\b|\bq12h\b|\btwice\b|\bbid\b|\bb\.i\.d\b|\bbd\b|\btwo times\b|\b2x\b", re.I), 2.0),
]
_WEEKLY = re.compile(r"\b(?:once\s+weekly|weekly|every week|once a week|per week|/week)\b", re.I)
_PER_DAY_TOTAL = re.compile(r"^\s*(?:/\s*day|per day|a day in total|total)\b", re.I)

_ROUTE_RULES: List[Tuple[str, re.Pattern]] = [
    ("nebulized", re.compile(r"\bnebuli[sz]\w*\b", re.I)),     # treated as 'inhalation' unless the dose table has a nebulised entry
    ("inhalation", re.compile(r"\b(?:inhal\w*|puffs?|turbuhaler|inhaler|mdi|nebuli[sz]\w*|spacer)\b", re.I)),
    ("topical", re.compile(r"\b(?:topical\w*|gel|cream|ointment|patch|eye ?drops?)\b", re.I)),
    ("iv", re.compile(r"\b(?:intravenous\w*|iv|infusion)\b", re.I)),
    ("sc", re.compile(r"\b(?:subcutaneous\w*|subcut|sc)\b", re.I)),
    ("im", re.compile(r"\b(?:intramuscular\w*|im)\b", re.I)),
    ("sublingual", re.compile(r"\bsublingual\w*\b", re.I)),
    ("oral", re.compile(r"\b(?:oral\w*|by mouth|tablets?|capsules?|swallow\w*)\b", re.I)),
]


def infer_route(text: str) -> Optional[str]:
    for route, pat in _ROUTE_RULES:
        if pat.search(text):
            return route
    return None


_DAILY = re.compile(r"\b(?:once daily|once a day|daily|every day|qd|od|each day|morning|at night|nocte)\b", re.I)


def infer_frequency(text_after_dose: str) -> Tuple[float, str]:
    """(doses per day, label) for the frequency phrase NEAREST the dose.

    'weekly' returns (1.0, 'weekly'); no phrase returns (1.0, 'unspecified'). The nearest phrase wins: in
    'Famotidine 20mg once daily at bedtime (renally reduced dose from standard 20mg BID)' the frequency of the prescribed
    dose is 'once daily', not the 'BID' of the regimen it replaces."""
    if _PER_DAY_TOTAL.match(text_after_dose):
        return 1.0, "total per day"
    candidates: List[Tuple[int, float, str]] = []
    m = _WEEKLY.search(text_after_dose)
    if m:
        candidates.append((m.start(), 1.0, "weekly"))
    for pat, per_day in _FREQ_RULES:
        m = pat.search(text_after_dose)
        if m:
            candidates.append((m.start(), per_day, f"x{per_day:g}/day"))
    m = _DAILY.search(text_after_dose)
    if m:
        candidates.append((m.start(), 1.0, "once daily"))
    if not candidates:
        return 1.0, "unspecified"
    _, per_day, label = min(candidates, key=lambda c: c[0])
    return per_day, label


def parse_dose_events(text: str, drug_names: Iterable[str]) -> List[Dict[str, Any]]:
    """Find '<drug> ... <amount><unit>' occurrences and attach frequency and route.

    Returns dicts: drug, amount, unit, per_day, freq_label, route, clause. The dose must fall within 45
    characters of the drug name and inside the same clause; weight-based doses (mg/kg) are ignored."""
    names = sorted({d.lower() for d in drug_names if d}, key=len, reverse=True)
    events: List[Dict[str, Any]] = []
    for clause in _CLAUSE_SPLIT.split(text):
        if not clause or not clause.strip():
            continue
        for name in names:
            for m in _word_re(name).finditer(clause):
                window = clause[m.end(): m.end() + 45 + 30]
                d = _DOSE.search(window[:45 + 12])
                if not d or d.start() > 45:
                    continue
                # Stop if another dose-bearing drug intervenes between this drug and its dose
                between = window[: d.start()]
                if any(_word_re(other).search(between) for other in names if other != name and len(other) > 3):
                    continue
                after = clause[m.end() + d.end(): m.end() + d.end() + 70]
                nxt = _DOSE.search(after)
                if nxt:
                    after = after[:nxt.start()]      # a later dose belongs to a different regimen
                per_day, label = infer_frequency(after)
                events.append({
                    "drug": name,
                    "amount": float(d.group(1)),
                    "unit": d.group(2).lower().replace("µg", "mcg"),
                    "per_day": per_day,
                    "freq_label": label,
                    "route": infer_route(clause),
                    "clause": clause.strip(),
                })
    # de-duplicate (a drug matched through both its brand-less and combined names)
    seen, unique = set(), []
    for e in events:
        key = (e["drug"], e["amount"], e["unit"], e["clause"])
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique
