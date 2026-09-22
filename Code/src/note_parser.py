"""
Clinical note entity parser
===========================
Turns a free-text triage/doctor note into the structured patient profile the CSVE consumes. Rule-based, offline,
deterministic. Output schema (unchanged from earlier versions): age, gender, is_pregnant, egfr, lvef, heart_rate,
systolic_bp, diastolic_bp, qtc_ms, potassium_meq, hepatic_impairment, temperature_f, conditions,
current_medications, allergies, raw_note, plus a ``*_reported`` flag for every measured value so downstream code
can tell a real measurement from a default. New: ``egfr_source`` and ``parse_notes`` (human-readable warnings).

Design rules
  * Safety first: a comparison sign is honoured ("eGFR <30" means BELOW 30 and is stored as 29, so that every
    `eGFR < 30` contraindication fires), and an unreadable value keeps the safe default instead of a wrong number.
  * Negation is understood for conditions, pregnancy, allergies and medications ("denies chest pain", "no history of
    asthma", "not pregnant", "no known drug allergies", "stopped warfarin", "not on metformin").
  * Plausibility bounds on every number, so "12/05" (a date) is never read as a blood pressure and "35F" (35-year-old
    female) is never read as a temperature.
  * Creatinine is converted to eGFR with CKD-EPI 2021 when no eGFR is given; CKD stage words are mapped to a
    representative eGFR. Both are flagged in ``egfr_source`` / ``parse_notes``.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_GUIDELINE_DIR = os.path.join(_HERE, "..", "data", "guidelines")

# ------------------------------------------------------------------------------------------------
# Negation
# ------------------------------------------------------------------------------------------------
_NEG_CUES = re.compile(
    r"\b(?:no|denies|denied|denying|without|negative for|neg for|free of|absence of|ruled out|rule out|never|nil|"
    r"no history of|no h/o|no hx of|no evidence of|no signs? of|does not have|doesn't have|has no|had no|"
    r"no known|not known to have)\b", re.I)
_BREAKERS = re.compile(r"[.;:\n]|\b(?:but|however|although|except)\b", re.I)
# once one of these appears after a negation cue, the negation no longer applies to the term that follows
_POSITIVE = re.compile(r"\b(?:has|have|had|with|on|taking|takes|known|diagnosed|presents?|presenting|reports?|"
                       r"complains?|c/o|admitted|is|was|are|currently)\b", re.I)


def _cue_applies(pre: str, cues: "re.Pattern[str]") -> bool:
    """Does the LAST negation cue in ``pre`` (same clause) still govern the end of ``pre``?"""
    last = None
    for m in _BREAKERS.finditer(pre):
        last = m.end()
    if last is not None:
        pre = pre[last:]
    cue = None
    for m in cues.finditer(pre):
        cue = m
    if cue is None:
        return False
    between = pre[cue.end():]
    return not _POSITIVE.search(between)


def is_negated(text: str, pos: int, window: int = 60) -> bool:
    """True if a negation cue precedes ``pos`` in the same clause with no 'positive' word (has/on/with/...) in
    between. Commas continue a negated list: 'denies fever, cough and chest pain' negates all three, while
    'no PMH, on lisinopril, has CKD' does not negate CKD."""
    return _cue_applies(text[max(0, pos - window): pos], _NEG_CUES)


_MED_NEG = re.compile(
    r"\b(?:not on|not taking|not currently on|stopped|stop|discontinued|d/c|d/c'd|no longer (?:on|taking)|off|ceased|"
    r"held|withheld|never (?:on|took|taken)|no|denies taking|previously on|was on|used to take|came off)\b", re.I)


def med_negated(text: str, pos: int, window: int = 32) -> bool:
    return _cue_applies(text[max(0, pos - window): pos], _MED_NEG)


# ------------------------------------------------------------------------------------------------
# Renal
# ------------------------------------------------------------------------------------------------
def ckd_epi_2021(scr_mg_dl: float, age: float, female: Optional[bool]) -> int:
    """CKD-EPI 2021 (race-free) eGFR in mL/min/1.73m2. Unknown sex -> the lower (safer) of the two estimates."""
    def calc(is_female: bool) -> float:
        kappa, alpha = (0.7, -0.241) if is_female else (0.9, -0.302)
        r = scr_mg_dl / kappa
        return 142.0 * (min(r, 1.0) ** alpha) * (max(r, 1.0) ** -1.200) * (0.9938 ** age) * (1.012 if is_female else 1.0)
    if female is None:
        return int(round(min(calc(True), calc(False))))
    return int(round(calc(female)))


_CKD_STAGE_EGFR = {"1": 95, "2": 75, "3": 45, "3a": 52, "3b": 38, "4": 22, "5": 10}

# ------------------------------------------------------------------------------------------------
# Vocabularies
# ------------------------------------------------------------------------------------------------
_ALLERGENS = {
    "Paracetamol": ["paracetamol", "paracetomol", "acetaminophen", "tylenol", "panadol"],
    "Insulin": ["insulin", "insuline", "humalog", "novolog", "lantus"],
    "Epinephrine": ["epinephrine", "epinepherine", "adrenaline"],
    "Penicillin": ["penicillin", "penecillin", "amoxicillin", "ampicillin"],
    "Aspirin": ["aspirin", "acetylsalicylic"],
    "Sulfa": ["sulfa", "sulfonamide", "bactrim", "septra"],
    "Latex": ["latex"],
    "Gluten": ["gluten"],
    "Peanuts": ["peanut", "peanuts"],
    "Morphine": ["morphine", "codeine", "opioid", "tramadol"],
}

_CONDITIONS: List[Tuple[str, List[str]]] = [
    ("Non-Verbal / Communication Impairment", [r"non[- ]verbal"]),
    ("Dextrocardia / Anatomical Situs Inversus", [r"dextrocardia", r"reversal of heart", r"heart on (?:the )?right side"]),
    ("Acute Angina / Chest Pain", [r"chest pain"]),
    ("Angina Pectoris", [r"angina"]),
    ("Coronary Artery Disease", [r"coronary artery disease", r"\bcad\b", r"ischemic heart disease", r"\bihd\b"]),
    ("Hypertension", [r"hypertension", r"\bhtn\b", r"high blood pressure"]),
    ("Type 2 Diabetes", [r"type 2 diabetes", r"\bt2dm\b", r"diabet(?:es|ic)"]),
    ("Bronchial Asthma", [r"asthma"]),
    ("COPD", [r"\bcopd\b", r"chronic obstructive"]),
    ("Sepsis", [r"sepsis", r"septic"]),
    ("Community-Acquired Pneumonia", [r"pneumonia"]),
    ("Acute Gout Flare", [r"\bgout\b"]),
    ("GERD / Acid Reflux", [r"\bgerd\b", r"acid reflux", r"reflux (?:disease|oesophagitis|esophagitis)"]),
    ("Peptic Ulcer Disease", [r"peptic ulcer", r"gastric ulcer", r"duodenal ulcer"]),
    ("Acute Gastroenteritis / Vomiting", [r"vomit\w*", r"gastroenteritis", r"diarrh\w+"]),
    ("Dehydration", [r"dehydrat\w+"]),
    ("Dizziness / Vertigo", [r"dizz\w+", r"vertigo", r"light-?headed"]),
    ("Health Anxiety / Hypochondriasis", [r"hypochondriac"]),
    ("Congestive Heart Failure", [r"heart failure", r"\bchf\b", r"\bhfref\b", r"\bhfpef\b"]),
    ("Atrial Fibrillation", [r"atrial fibrillation", r"\bafib\b", r"\baf\b"]),
    ("Major Depressive Disorder", [r"depress\w+"]),
    ("Bipolar Disorder", [r"bipolar"]),
    ("Epileptic Seizure Disorder", [r"epilep\w+", r"seizure\w*"]),
    ("Acute Migraine Attack", [r"migraine\w*"]),
    ("Benign Prostatic Hyperplasia", [r"\bbph\b", r"prostatic hyperplasia", r"enlarged prostate"]),
    ("Glaucoma", [r"glaucoma"]),
    ("Hypothyroidism", [r"hypothyroid\w*"]),
    ("Rheumatoid Arthritis", [r"rheumatoid arthritis", r"\bra\b(?= flare| patient)"]),
    ("Osteoarthritis", [r"osteoarthritis"]),
    ("Osteoporosis", [r"osteoporosis"]),
    ("Tuberculosis", [r"\btuberculosis\b", r"\btb\b"]),
    ("Urinary Tract Infection", [r"\buti\b", r"cystitis", r"urinary tract infection"]),
    ("Hyperkalemia", [r"hyperkal[a]?emi\w*"]),
    ("Hyponatremia", [r"hyponatr[a]?emi\w*"]),
    ("Thrombocytopenia", [r"thrombocytopeni\w*"]),
    ("Hemophilia / Bleeding Disorder", [r"hemophilia", r"haemophilia", r"bleeding disorder"]),
    ("Peptic/GI Bleeding", [r"gi bleed\w*", r"gastrointestinal bleed\w*"]),
]

_MED_DISPLAY_EXTRA = ["paroxetine", "clonazepam", "sertraline", "fluoxetine", "citalopram", "escitalopram", "venlafaxine",
                      "duloxetine", "diazepam", "alprazolam", "lorazepam", "phenelzine", "lithium", "haloperidol",
                      "quetiapine", "olanzapine", "sildenafil", "tadalafil", "nitroglycerin", "isosorbide", "warfarin",
                      "apixaban", "rivaroxaban", "clopidogrel", "aspirin", "lisinopril", "losartan", "enalapril", "ramipril",
                      "metformin", "glimepiride", "empagliflozin", "dapagliflozin", "amlodipine", "nifedipine", "diltiazem",
                      "verapamil", "bisoprolol", "metoprolol", "carvedilol", "propranolol", "spironolactone", "eplerenone",
                      "furosemide", "amiodarone", "digoxin", "atorvastatin", "rosuvastatin", "simvastatin", "gemfibrozil",
                      "methotrexate", "valproate", "carbamazepine", "levetiracetam", "gabapentin", "pregabalin", "tramadol",
                      "morphine", "oxycodone", "codeine", "fentanyl", "allopurinol", "colchicine", "prednisone", "prednisolone",
                      "levothyroxine", "omeprazole", "pantoprazole", "naproxen", "ibuprofen", "diclofenac", "insulin",
                      "hydrochlorothiazide", "indapamide", "azathioprine", "hydroxychloroquine", "tiotropium", "salbutamol",
                      "amoxicillin", "ciprofloxacin", "clarithromycin", "azithromycin", "doxycycline", "calcium", "ferrous sulfate"]

_DRUG_CACHE: Optional[List[str]] = None


def _drug_names() -> List[str]:
    """All drug names the rule tables know + the extra list above (longest first for greedy matching)."""
    global _DRUG_CACHE
    if _DRUG_CACHE is not None:
        return _DRUG_CACHE
    names = set(_MED_DISPLAY_EXTRA)
    try:
        with open(os.path.join(_GUIDELINE_DIR, "posology_limits.json"), "r", encoding="utf-8") as f:
            names.update(json.load(f).get("drugs", {}).keys())
        with open(os.path.join(_GUIDELINE_DIR, "contraindications_matrix.json"), "r", encoding="utf-8") as f:
            cm = json.load(f)
        for r in cm.get("drug_drug_interactions", []):
            names.update((r["drug_a"].lower(), r["drug_b"].lower()))
        for r in cm.get("organ_specific_contraindications", []):
            names.add(r["drug"].lower())
    except (OSError, ValueError, KeyError):
        pass
    _DRUG_CACHE = sorted((n for n in names if len(n) > 3), key=len, reverse=True)
    return _DRUG_CACHE


_DOSE_UNIT = r"(?:mg|g|mcg|µg|units?|iu|ml)"


# ------------------------------------------------------------------------------------------------
# Parser
# ------------------------------------------------------------------------------------------------
def _allergic_to(text: str, alias: str) -> bool:
    """True if ``alias`` is mentioned in an allergy context (and that context is not negated)."""
    for am in re.finditer(r"\b" + re.escape(alias) + r"\b", text, re.I):
        ctx = text[max(0, am.start() - 40): am.end() + 25]
        if re.search(r"allerg|anaphyla|hypersensitiv|reaction to|rash (?:to|with)", ctx, re.I) and \
                not re.search(r"\b(?:not|no|non|isn'?t)\b[^.;]{0,15}allerg", ctx, re.I):
            return True
    return False


_NOT_ALLERGEN_START = re.compile(
    r"^(?:taking|takes|on|with|has|have|had|history|hx|currently|presenting|presents?|complains?|reports?|"
    r"diagnosed|known|no|none|nkda|denies|prescribe\w*|start\w*|needs?|requires?|requesting)\b", re.I)


def _is_allergen_item(item: str) -> bool:
    """One comma-separated item after 'allergic to': is it still part of the allergy list?"""
    c = item.strip()
    if len(c) < 3 or len(c.split()) > 3 or re.search(r"\d", c):
        return False
    if _NOT_ALLERGEN_START.match(c):
        return False
    if len(c) <= 5 and c.isupper():          # CAD, CHF, COPD ... are diagnoses, not allergens
        return False
    if any(re.search(pat, c, re.I) for _, pats in _CONDITIONS for pat in pats):
        return False
    return True


def _in_range(v: float, lo: float, hi: float) -> bool:
    return lo <= v <= hi


def parse_clinical_note(text: str) -> Dict[str, Any]:
    raw = text.strip()
    profile: Dict[str, Any] = {
        "age": 50, "age_reported": False, "gender": "Unknown", "is_pregnant": False,
        "egfr": 90, "egfr_reported": False, "egfr_source": "default",
        "lvef": 60, "lvef_reported": False, "heart_rate": 75, "heart_rate_reported": False,
        "systolic_bp": 120, "diastolic_bp": 80, "bp_reported": False,
        "qtc_ms": 420, "qtc_reported": False, "potassium_meq": 4.2, "potassium_reported": False,
        "hepatic_impairment": "None", "hepatic_reported": False, "temperature_f": None,
        "conditions": [], "current_medications": [], "allergies": [], "raw_note": raw, "parse_notes": [],
    }
    notes: List[str] = profile["parse_notes"]
    conds: List[str] = profile["conditions"]
    work = raw

    # ---- 0. temperature (first, and only when plausible, so '35F' stays an age+sex) ------------
    t_val: Optional[float] = None
    tm = re.search(r"(?:\btemp(?:erature)?\b\s*[:=]?\s*)(\d{2,3}(?:\.\d+)?)\s*(?:°\s*)?([FfCc])?\b", work, re.I)
    span = None
    if tm:
        v = float(tm.group(1))
        unit = (tm.group(2) or ("C" if v < 50 else "F")).upper()
        if unit == "C" and _in_range(v, 34, 43):
            t_val, span = round(v * 9 / 5 + 32, 1), tm.span()
        elif unit == "F" and _in_range(v, 90, 110):
            t_val, span = v, tm.span()
    if t_val is None:
        tm2 = re.search(r"(\d{2,3}(?:\.\d+)?)\s*°\s*([FfCc])\b|(\d{2,3}(?:\.\d+)?)\s*(?:fever)\b", work, re.I)
        if tm2:
            v = float(tm2.group(1) or tm2.group(3))
            unit = (tm2.group(2) or ("C" if v < 50 else "F")).upper()
            if unit == "C" and _in_range(v, 34, 43):
                t_val, span = round(v * 9 / 5 + 32, 1), tm2.span()
            elif unit == "F" and _in_range(v, 90, 110):
                t_val, span = v, tm2.span()
    if t_val is not None:
        profile["temperature_f"] = t_val
        if t_val >= 100.4:
            conds.append(f"Acute Fever ({t_val}°F)")
        work = work[:span[0]] + " [TEMP] " + work[span[1]:]

    # ---- 1. age & sex --------------------------------------------------------------------------
    m_ag = re.search(r"\b(\d{1,3})\s*(?:yo|y/o|y\.o\.)?\s*([MmFf])\b(?!\s*/)", work)
    m_yo = re.search(r"\b(\d{1,3})\s*[- ]?(?:yo|y/o|y\.o\.|(?:years?|yrs?)[- ]?old)\b", work, re.I)
    m_age = re.search(r"\bage[d]?\s*(?:is|of|:|=)?\s*(\d{1,3})\b|\b(\d{1,3})\s*age\b", work, re.I)
    m_cs = re.search(r"\b(\d{1,3})\s*,?\s*(female|male|woman|man|girl|boy)\b", work, re.I)
    m_lead = re.match(r"\s*(\d{1,3})\b(?!\s*/)", work)
    age = None
    if m_ag and _in_range(int(m_ag.group(1)), 0, 120):
        age = int(m_ag.group(1))
        profile["gender"] = "Male" if m_ag.group(2).upper() == "M" else "Female"
    elif m_yo and _in_range(int(m_yo.group(1)), 0, 120):
        age = int(m_yo.group(1))
    elif m_age and _in_range(int(m_age.group(1) or m_age.group(2)), 0, 120):
        age = int(m_age.group(1) or m_age.group(2))
    elif m_cs and _in_range(int(m_cs.group(1)), 0, 120):
        age = int(m_cs.group(1))
        profile["gender"] = "Female" if m_cs.group(2).lower() in ("female", "woman", "girl") else "Male"
    elif m_lead and _in_range(int(m_lead.group(1)), 0, 115):
        age = int(m_lead.group(1))
    if age is not None:
        profile["age"], profile["age_reported"] = age, True
    if profile["gender"] == "Unknown":
        if re.search(r"\b(?:female|woman|girl|lady|she|her)\b", work, re.I):
            profile["gender"] = "Female"
        elif re.search(r"\b(?:male|man|boy|gentleman|he|his)\b", work, re.I):
            profile["gender"] = "Male"

    # ---- 2. pregnancy (negation aware) ----------------------------------------------------------
    for pm in re.finditer(r"(?:(\d{1,2})\s*weeks?\s*)?(?:preg\w*|gestat\w*|trimester\w*)", work, re.I):
        pre = work[max(0, pm.start() - 24): pm.start()]
        post = work[pm.end(): pm.end() + 30]
        if is_negated(work, pm.start()) or re.search(r"\b(?:not|isn'?t|is not|non|no)\b\s*(?:currently\s*)?$", pre, re.I) \
                or re.search(r"\b(?:test|hcg)\b[^.;]{0,12}\bnegative\b", post, re.I):
            notes.append("pregnancy mentioned but negated -> not pregnant")
            continue
        profile["is_pregnant"], profile["gender"] = True, "Female"
        conds.append(f"Pregnancy ({pm.group(1)} Weeks Gestation)" if pm.group(1) else "Pregnancy")
        break

    # ---- 3. blood pressure (plausible, not a date) ---------------------------------------------
    best = None
    for bm in re.finditer(r"(?<![\d/])(\d{2,3})\s*/\s*(\d{2,3})(?![\d/])", work):
        s, d = int(bm.group(1)), int(bm.group(2))
        if not (_in_range(s, 60, 300) and _in_range(d, 30, 200) and s > d):
            continue
        if re.search(r"\d\s*/\s*\d+\s*/\s*\d", work[max(0, bm.start() - 3): bm.end() + 4]):
            continue  # part of a dd/mm/yyyy date
        keyword = re.search(r"(?:\bbp\b|blood pressure)\s*[:=]?\s*$", work[max(0, bm.start() - 18): bm.start()], re.I)
        if keyword:
            best = (s, d)
            break
        best = best or (s, d)
    if best:
        profile["systolic_bp"], profile["diastolic_bp"], profile["bp_reported"] = best[0], best[1], True
        if best[0] >= 140 or best[1] >= 90:
            conds.append("Hypertension (Stage 2)")

    # ---- 4. heart rate ------------------------------------------------------------------------
    hm = re.search(r"\b(?:hr|pulse|heart rate)\b\s*(?:is|of|:|=)?\s*(\d{2,3})\b", work, re.I)
    if hm and _in_range(int(hm.group(1)), 20, 250):
        hr = int(hm.group(1))
        profile["heart_rate"], profile["heart_rate_reported"] = hr, True
        if hr > 100:
            conds.append(f"Sinus Tachycardia (HR {hr} BPM)")
        elif hr < 60:
            conds.append(f"Bradycardia (HR {hr} BPM)")

    # ---- 5. renal ------------------------------------------------------------------------------
    em = re.search(r"\b(?:egfr|gfr)\b\s*(?:is|of|:|=)?\s*(<=|>=|<|>|≤|≥)?\s*(\d{1,3})", work, re.I)
    if em and _in_range(int(em.group(2)), 1, 200):
        val = int(em.group(2))
        sign = em.group(1) or ""
        if sign in ("<", "≤", "<="):
            val = max(1, val - 1) if sign == "<" else val
            notes.append(f"eGFR '{sign}{em.group(2)}' read as {val} (below the stated bound, so every eGFR<{em.group(2)} rule fires)")
        elif sign in (">", "≥", ">="):
            val = val + 1 if sign == ">" else val
        profile["egfr"], profile["egfr_reported"], profile["egfr_source"] = val, True, "reported"
    if not profile["egfr_reported"]:
        cm = re.search(r"\b(?:serum\s+)?(?:creatinine|scr)\b\s*(?:is|of|:|=)?\s*(\d+(?:\.\d+)?)\s*(mg/dl|umol/l|µmol/l|micromol/l)?", work, re.I)
        if cm:
            scr = float(cm.group(1))
            unit = (cm.group(2) or "").lower()
            if unit in ("umol/l", "µmol/l", "micromol/l") or (not unit and scr > 15):
                scr = scr / 88.4
            if _in_range(scr, 0.2, 20):
                female = True if profile["gender"] == "Female" else (False if profile["gender"] == "Male" else None)
                g = ckd_epi_2021(scr, profile["age"], female)
                profile["egfr"], profile["egfr_reported"] = max(1, g), True
                profile["egfr_source"] = "estimated from creatinine (CKD-EPI 2021)"
                notes.append(f"eGFR {g} estimated from creatinine {scr:.2f} mg/dL"
                             + ("" if profile["age_reported"] else " (age not stated: assumed 50)")
                             + ("" if female is not None else " (sex not stated: lower estimate used)"))
    if not profile["egfr_reported"]:
        sm = re.search(r"\b(?:ckd|chronic kidney disease)\s*(?:stage\s*)?(\d[ab]?)\b", work, re.I)
        if sm and sm.group(1).lower() in _CKD_STAGE_EGFR:
            profile["egfr"], profile["egfr_reported"] = _CKD_STAGE_EGFR[sm.group(1).lower()], True
            profile["egfr_source"] = f"inferred from CKD stage {sm.group(1)}"
            notes.append(f"eGFR {profile['egfr']} inferred from 'CKD stage {sm.group(1)}'")
            conds.append(f"CKD Stage {sm.group(1)}")
    if profile["egfr_reported"]:
        if profile["egfr"] < 30:
            conds.append("Severe Renal Impairment (CKD Stage 4/5)")
        elif profile["egfr"] < 60:
            conds.append("Chronic Kidney Disease (CKD Stage 3)")

    # ---- 6. cardiac ---------------------------------------------------------------------------
    lm = re.search(r"\b(?:lvef|ef|ejection fraction)\b\s*(?:is|of|:|=)?\s*(\d{1,2})\s*%?", work, re.I)
    if lm and _in_range(int(lm.group(1)), 5, 80):
        profile["lvef"], profile["lvef_reported"] = int(lm.group(1)), True
        if profile["lvef"] < 40:
            conds.append("Heart Failure with Reduced Ejection Fraction (HFrEF)")
    qm = re.search(r"\b(?:qtc|qt interval)\b\s*(?:is|of|:|=)?\s*(\d{3})\b", work, re.I)
    if qm and _in_range(int(qm.group(1)), 250, 700):
        profile["qtc_ms"], profile["qtc_reported"] = int(qm.group(1)), True

    # ---- 7. potassium --------------------------------------------------------------------------
    km = re.search(r"(?:\bk\+|\bpotassium\b|\bserum k\b|\bk\b)\s*(?:is|of|:|=)?\s*(\d(?:\.\d+)?)", work, re.I)
    if km and _in_range(float(km.group(1)), 1.5, 9.5):
        profile["potassium_meq"], profile["potassium_reported"] = float(km.group(1)), True
        if profile["potassium_meq"] > 5.0:
            conds.append("Hyperkalemia")
        elif profile["potassium_meq"] < 3.5:
            conds.append("Hypokalemia")

    # ---- 8. hepatic ----------------------------------------------------------------------------
    hep_terms = list(re.finditer(
        r"\b(cirrhosis|cirrhotic|liver failure|hepatic failure|decompensated|hepatic impairment|liver disease|"
        r"hepatitis|fatty liver|nafld|elevated (?:lfts?|transaminases)|transaminitis|child[- ]?pugh\s*[abc])\b", work, re.I))
    for hm2 in hep_terms:
        if is_negated(work, hm2.start()):
            continue
        term = hm2.group(1).lower()
        window = work[max(0, hm2.start() - 25): hm2.end() + 25].lower()
        if re.search(r"child[- ]?pugh\s*c", term) or term in ("cirrhosis", "cirrhotic", "liver failure", "hepatic failure", "decompensated"):
            level = "Severe"
        elif re.search(r"child[- ]?pugh\s*b", term):
            level = "Moderate"
        elif re.search(r"child[- ]?pugh\s*a", term):
            level = "Mild"
        else:
            level = "Mild"
        if "severe" in window:
            level = "Severe"
        elif "moderate" in window and level != "Severe":
            level = "Moderate"
        profile["hepatic_impairment"], profile["hepatic_reported"] = level, True
        conds.append("Hepatic Impairment / Cirrhosis" if level == "Severe" else f"Hepatic Impairment ({level})")
        if term.startswith("hepatitis") and level == "Mild":
            notes.append("'hepatitis' without a severity qualifier read as MILD hepatic impairment - confirm liver function")
        break

    # ---- 9. allergies ------------------------------------------------------------------------
    allergies: List[str] = []
    if re.search(r"\b(?:no known (?:drug )?allergies|nkda|nka|no allergies|denies (?:any )?allergies|no drug allergies)\b", work, re.I):
        pass
    else:
        for canon, aliases in _ALLERGENS.items():
            if any(_allergic_to(work, alias) for alias in aliases):
                allergies.append(canon)
        for pm in re.finditer(r"\b([A-Za-z0-9\-]+)\s+(?:allergy|allergies)\b", work, re.I):
            a = pm.group(1).strip().lower()
            if a not in ("no", "none", "drug", "food", "known", "any", "nkda") and not is_negated(work, pm.start()):
                canon = next((c for c, al in _ALLERGENS.items() if any(a.startswith(x[:6]) for x in al)), a.title())
                allergies.append(canon)
        for pm in re.finditer(r"\b(?:allergic to|allergy to|allergies?)\b\s*[:=]?\s*([^.;\n]+)", work, re.I):
            if is_negated(work, pm.start()):
                continue
            for item in re.split(r",|/|&|\band\b", pm.group(1)):
                c = item.strip()
                if not _is_allergen_item(c):
                    break      # the allergy list has ended ("..., taking Sildenafil 50mg, CAD")
                canon = next((k for k, al in _ALLERGENS.items() if any(x in c.lower() for x in al)), c.title())
                allergies.append(canon)
    profile["allergies"] = list(dict.fromkeys(allergies))

    # ---- 10. medications ---------------------------------------------------------------------
    meds: List[str] = []
    allergy_blob = " ".join(profile["allergies"]).lower()
    for name in _drug_names():
        for mm in re.finditer(r"\b" + re.escape(name) + r"\b", work, re.I):
            if name in allergy_blob or any(name in a.lower() or a.lower() in name for a in profile["allergies"]):
                break
            if med_negated(work, mm.start()) or re.search(r"allerg\w*\s*(?:to)?\s*$", work[max(0, mm.start() - 20): mm.start()], re.I):
                continue
            ctx_l = work[max(0, mm.start() - 14): mm.start()]
            ctx_r = work[mm.end(): mm.end() + 14]
            dm = re.search(r"(\d+(?:\.\d+)?\s*" + _DOSE_UNIT + r")\s*$", ctx_l, re.I) or \
                re.match(r"\s*(\d+(?:\.\d+)?\s*" + _DOSE_UNIT + r")\b", ctx_r, re.I)
            disp = name.title()
            meds.append(f"{disp} {dm.group(1).strip()}" if dm else disp)
            break
    profile["current_medications"] = list(dict.fromkeys(meds))

    # ---- 11. conditions ----------------------------------------------------------------------
    for canon, patterns in _CONDITIONS:
        for pat in patterns:
            for cm2 in re.finditer(pat, work, re.I):
                if is_negated(work, cm2.start()):
                    notes.append(f"'{cm2.group(0)}' negated -> not recorded")
                    continue
                if canon not in conds:
                    conds.append(canon)
                break
            else:
                continue
            break

    profile["conditions"] = list(dict.fromkeys(conds))
    return profile
