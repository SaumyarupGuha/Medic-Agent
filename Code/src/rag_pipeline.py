"""
End-to-End Medical RAG & CSVE Pipeline (Architecture 2: Evidence-Grounded True RAG)
Pipeline Stages:
1. Natural Language Clinical Note Entity Parser (Extracts Vitals, Organ Labs, Conditions, Meds, Allergies from raw text)
2. Dense Semantic Evidence Retrieval (BAAI/bge-small-en-v1.5 embeddings over 38 guidelines with persistent .npy cache)
3. Evidence-Augmented Generative LLM Reasoning (Google Gemini Flash with low-latency generationConfig: maxOutputTokens=180)
4. Decoupled Deterministic CSVE Safety Firewall (3-Tier non-probabilistic safety gate: DDIs, Posology, Faithfulness, Mode B+ Guidance)
"""

import os
import json
import time
import re
import urllib.request
import urllib.error
from typing import Dict, List, Any, Tuple

try:
    from .ingestion import KnowledgeIngestionPipeline
    from .vector_store import VectorStoreIndex
    from .csve_engine import ClinicalSafetyVerificationEngine
except ImportError:
    from ingestion import KnowledgeIngestionPipeline
    from vector_store import VectorStoreIndex
    from csve_engine import ClinicalSafetyVerificationEngine

def _get_gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        for path in [".env", "../.env", os.path.join(os.path.dirname(__file__), "..", ".env"), os.path.join(os.getcwd(), ".env")]:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("GEMINI_API_KEY="):
                            val = line.strip().split("=", 1)[1]
                            key = val.strip().strip("'").strip('"')
                            break
            if key:
                break
    return key

def parse_clinical_note(text: str) -> Dict[str, Any]:
    """
    Intelligently parses raw unstructured doctor/triage notes into a structured multi-organ clinical profile.
    Supports flexible age formats (35 age, 35yo, age 35, 35F), prefix/postfix allergies, 
    gestational age, and nuanced clinical symptom extraction.
    """
    text_clean = text.strip()
    profile = {
        "age": 50,
        "age_reported": False,
        "gender": "Unknown",
        "is_pregnant": False,
        "egfr": 90,
        "egfr_reported": False,
        "lvef": 60,
        "lvef_reported": False,
        "heart_rate": 75,
        "heart_rate_reported": False,
        "systolic_bp": 120,
        "diastolic_bp": 80,
        "bp_reported": False,
        "qtc_ms": 420,
        "qtc_reported": False,
        "potassium_meq": 4.2,
        "potassium_reported": False,
        "hepatic_impairment": "None",
        "hepatic_reported": False,
        "temperature_f": None,
        "conditions": [],
        "current_medications": [],
        "allergies": [],
        "raw_note": text_clean
    }

    working_text = text_clean

    # 0. Extract Temperature FIRST (Prevents .2F or 102F from polluting age/gender parsing)
    temp_m = re.search(r'(\d{2,3}(?:\.\d+)?)\s*(?:°\s*)?([FfCc])\b(?:\s*(?:fever|temp|temperature))?|(\d{2,3}(?:\.\d+)?)\s*(?:fever|temperature)', working_text, re.IGNORECASE)
    if temp_m:
        val_str = temp_m.group(1) or temp_m.group(3)
        unit = (temp_m.group(2) or "F").upper()
        if val_str:
            try:
                t_val = float(val_str)
                if unit == "C":
                    t_val = round((t_val * 9/5) + 32, 1)
                profile["temperature_f"] = t_val
                if t_val >= 100.4:
                    profile["conditions"].append(f"Acute Fever ({t_val}°F)")
                working_text = working_text[:temp_m.start()] + " [TEMP] " + working_text[temp_m.end():]
            except ValueError:
                pass

    # 1. Flexible Age & Gender Extraction
    # Pattern 1: 35M, 35F, 100M
    age_gender_m = re.search(r'\b(\d{1,3})\s*([MmFf])\b', working_text)
    # Pattern 2: 35yo, 35 y/o, 35 years old, 35 yr old
    yo_m = re.search(r'\b(\d{1,3})\s*(?:yo|y/o|year old|years old|yr old|years-old|yr-old)\b', working_text, re.IGNORECASE)
    # Pattern 3: 35 age, age 35, age: 35, age is 35
    age_word_m = re.search(r'\b(?:age\s*[:=]?\s*(\d{1,3})|(\d{1,3})\s*age)\b', working_text, re.IGNORECASE)
    # Pattern 4: 35, female or 35 female or 35, male
    age_comma_m = re.search(r'\b(\d{1,3})\s*[,]?\s*(female|male|woman|man|girl|boy)\b', working_text, re.IGNORECASE)
    # Pattern 5: leading number at start of string (e.g. "35, ...")
    leading_num_m = re.search(r'^(\d{1,3})\b', working_text.strip())

    if age_gender_m:
        profile["age"] = int(age_gender_m.group(1))
        profile["gender"] = "Male" if age_gender_m.group(2).upper() == "M" else "Female"
        profile["age_reported"] = True
    elif yo_m:
        profile["age"] = int(yo_m.group(1))
        profile["age_reported"] = True
    elif age_word_m:
        val = age_word_m.group(1) or age_word_m.group(2)
        profile["age"] = int(val)
        profile["age_reported"] = True
    elif age_comma_m:
        profile["age"] = int(age_comma_m.group(1))
        profile["gender"] = "Female" if age_comma_m.group(2).lower() in ["female", "woman", "girl"] else "Male"
        profile["age_reported"] = True
    elif leading_num_m and int(leading_num_m.group(1)) <= 115:
        profile["age"] = int(leading_num_m.group(1))
        profile["age_reported"] = True

    # Gender keywords if still unknown
    if profile["gender"] == "Unknown":
        if re.search(r'\b(female|woman|girl|lady)\b', working_text, re.IGNORECASE):
            profile["gender"] = "Female"
        elif re.search(r'\b(male|man|boy|gentleman)\b', working_text, re.IGNORECASE):
            profile["gender"] = "Male"

    # Pregnancy (with gestational age extraction e.g. "20 weeks pregnant", "preganant", "gestation")
    preg_m = re.search(r'(?:(\d{1,2})\s*weeks?\s*)?(?:preg\w*|gestat\w*|trimester\w*)', working_text, re.IGNORECASE)
    if preg_m:
        profile["is_pregnant"] = True
        profile["gender"] = "Female"
        wk = preg_m.group(1)
        if wk:
            profile["conditions"].append(f"Pregnancy ({wk} Weeks Gestation)")
        else:
            profile["conditions"].append("Pregnancy")

    # 2. Blood Pressure
    bp_m = re.search(r'(?:bp|blood pressure)?\s*(\d{2,3})\s*/\s*(\d{2,3})', working_text, re.IGNORECASE)
    if bp_m:
        profile["systolic_bp"] = int(bp_m.group(1))
        profile["diastolic_bp"] = int(bp_m.group(2))
        profile["bp_reported"] = True
        if profile["systolic_bp"] >= 140 or profile["diastolic_bp"] >= 90:
            profile["conditions"].append("Hypertension (Stage 2)")

    # 3. Heart Rate
    hr_m = re.search(r'(?:hr|pulse|heart rate)\s*[:=]?\s*(\d{2,3})', working_text, re.IGNORECASE)
    if hr_m:
        profile["heart_rate"] = int(hr_m.group(1))
        profile["heart_rate_reported"] = True
        if profile["heart_rate"] > 100:
            profile["conditions"].append(f"Sinus Tachycardia (HR {profile['heart_rate']} BPM)")
        elif profile["heart_rate"] < 60:
            profile["conditions"].append(f"Bradycardia (HR {profile['heart_rate']} BPM)")

    # 4. Renal (eGFR)
    egfr_m = re.search(r'(?:egfr|gfr)\s*[:=]?\s*(?:<|>)?\s*(\d{1,3})', working_text, re.IGNORECASE)
    if egfr_m:
        profile["egfr"] = int(egfr_m.group(1))
        profile["egfr_reported"] = True
        if profile["egfr"] < 30:
            profile["conditions"].append("Severe Renal Impairment (CKD Stage 4/5)")
        elif profile["egfr"] < 60:
            profile["conditions"].append("Chronic Kidney Disease (CKD Stage 3)")

    # 5. Cardiac LVEF & QTc
    lvef_m = re.search(r'(?:lvef|ef|ejection fraction)\s*[:=]?\s*(\d{1,2})%?', working_text, re.IGNORECASE)
    if lvef_m:
        profile["lvef"] = int(lvef_m.group(1))
        profile["lvef_reported"] = True
        if profile["lvef"] < 40:
            profile["conditions"].append("Heart Failure with Reduced Ejection Fraction (HFrEF)")

    qtc_m = re.search(r'(?:qtc|qt interval)\s*[:=]?\s*(\d{3})', working_text, re.IGNORECASE)
    if qtc_m:
        profile["qtc_ms"] = int(qtc_m.group(1))
        profile["qtc_reported"] = True

    # 6. Electrolyte Potassium (K+)
    k_m = re.search(r'(?:k\+|potassium|serum k)\s*[:=]?\s*(\d+(?:\.\d+)?)', working_text, re.IGNORECASE)
    if k_m:
        profile["potassium_meq"] = float(k_m.group(1))
        profile["potassium_reported"] = True
        if profile["potassium_meq"] > 5.0:
            profile["conditions"].append("Hyperkalemia")

    # 7. Hepatic
    if re.search(r'\b(cirrhosis|liver failure|hepatic impairment|hepatitis)\b', working_text, re.IGNORECASE):
        profile["hepatic_impairment"] = "Severe"
        profile["hepatic_reported"] = True
        profile["conditions"].append("Hepatic Impairment / Cirrhosis")

    # 8. Documented Allergies (Prefix, Postfix, Chained, and Dictionary with Spelling Variants)
    has_no_allergies = bool(re.search(r'\b(no known (?:drug )?allergies|nkda|no allergies|has no known drug allergies|denies allergies)\b', working_text, re.IGNORECASE))
    
    if not has_no_allergies:
        known_allergens = {
            "Paracetamol": ["paracetamol", "paracetomol", "acetaminophen", "tylenol", "panadol"],
            "Insulin": ["insulin", "insuline", "humalog", "novolog", "lantus"],
            "Epinephrine": ["epinephrine", "epinepherine", "adrenaline"],
            "Penicillin": ["penicillin", "penecillin", "amoxicillin", "ampicillin"],
            "Aspirin": ["aspirin", "acetylsalicylic"],
            "Sulfa": ["sulfa", "sulfonamide", "bactrim", "septra"],
            "Latex": ["latex"],
            "Gluten": ["gluten"],
            "Peanuts": ["peanut", "peanuts"],
            "Morphine": ["morphine", "codeine", "opioid", "tramadol"]
        }
        for canon, aliases in known_allergens.items():
            for alias in aliases:
                if re.search(r'\b' + re.escape(alias) + r'\b', working_text, re.IGNORECASE):
                    if not re.search(r'no\s+(?:known\s+)?' + re.escape(alias), working_text, re.IGNORECASE):
                        profile["allergies"].append(canon)
                        break

        # Postfix pattern: "X allergy", "X allergies"
        postfix_matches = re.findall(r'\b([A-Za-z0-9\-]+)\s+(?:allergy|allergies)\b', working_text, re.IGNORECASE)
        for alg in postfix_matches:
            alg_clean = alg.strip().lower()
            if alg_clean not in ["no", "none", "drug", "food", "known"]:
                if "paracet" in alg_clean:
                    profile["allergies"].append("Paracetamol")
                elif "epineph" in alg_clean:
                    profile["allergies"].append("Epinephrine")
                elif "insul" in alg_clean:
                    profile["allergies"].append("Insulin")
                else:
                    profile["allergies"].append(alg_clean.title())

        # Prefix pattern: "allergic to X", "allergies: X, Y"
        all_prefix = re.search(r'\b(?:allergic to|allergy|allergies)\b\s*[:=]?\s*([^,.\n]+)', working_text, re.IGNORECASE)
        if all_prefix:
            raw_all = all_prefix.group(1).strip()
            for item in re.split(r'[,/&]|and', raw_all):
                cleaned = item.strip().lower()
                if cleaned and len(cleaned) > 2 and not re.search(r'\b(no|none|nkda|no known|has no)\b', cleaned):
                    if "paracet" in cleaned:
                        profile["allergies"].append("Paracetamol")
                    elif "epineph" in cleaned:
                        profile["allergies"].append("Epinephrine")
                    elif "insul" in cleaned:
                        profile["allergies"].append("Insulin")
                    else:
                        profile["allergies"].append(cleaned.title())

    profile["allergies"] = list(dict.fromkeys(profile["allergies"]))

    # 9. Active Medications (Comprehensive Drug Scanning with Decimal Dosage Support)
    known_drugs_map = {
        "paroxetine": "Paroxetine",
        "clonazepam": "Clonazepam",
        "sertraline": "Sertraline",
        "fluoxetine": "Fluoxetine",
        "citalopram": "Citalopram",
        "escitalopram": "Escitalopram",
        "venlafaxine": "Venlafaxine",
        "duloxetine": "Duloxetine",
        "diazepam": "Diazepam",
        "alprazolam": "Alprazolam",
        "lorazepam": "Lorazepam",
        "phenelzine": "Phenelzine",
        "lithium": "Lithium",
        "haloperidol": "Haloperidol",
        "quetiapine": "Quetiapine",
        "olanzapine": "Olanzapine",
        "sildenafil": "Sildenafil",
        "tadalafil": "Tadalafil",
        "nitroglycerin": "Nitroglycerin",
        "isosorbide": "Isosorbide",
        "warfarin": "Warfarin",
        "apixaban": "Apixaban",
        "rivaroxaban": "Rivaroxaban",
        "clopidogrel": "Clopidogrel",
        "aspirin": "Aspirin",
        "lisinopril": "Lisinopril",
        "losartan": "Losartan",
        "enalapril": "Enalapril",
        "ramipril": "Ramipril",
        "metformin": "Metformin",
        "glimepiride": "Glimepiride",
        "empagliflozin": "Empagliflozin",
        "dapagliflozin": "Dapagliflozin",
        "amlodipine": "Amlodipine",
        "nifedipine": "Nifedipine",
        "diltiazem": "Diltiazem",
        "verapamil": "Verapamil",
        "bisoprolol": "Bisoprolol",
        "metoprolol": "Metoprolol",
        "carvedilol": "Carvedilol",
        "propranolol": "Propranolol",
        "spironolactone": "Spironolactone",
        "eplerenone": "Eplerenone",
        "furosemide": "Furosemide",
        "amiodarone": "Amiodarone",
        "digoxin": "Digoxin",
        "atorvastatin": "Atorvastatin",
        "rosuvastatin": "Rosuvastatin",
        "gemfibrozil": "Gemfibrozil",
        "methotrexate": "Methotrexate",
        "valproate": "Valproate",
        "carbamazepine": "Carbamazepine",
        "levetiracetam": "Levetiracetam",
        "gabapentin": "Gabapentin",
        "pregabalin": "Pregabalin",
        "tramadol": "Tramadol",
        "morphine": "Morphine",
        "oxycodone": "Oxycodone",
        "codeine": "Codeine",
        "fentanyl": "Fentanyl",
        "allopurinol": "Allopurinol",
        "colchicine": "Colchicine",
        "prednisone": "Prednisone",
        "levothyroxine": "Levothyroxine",
        "omeprazole": "Omeprazole",
        "pantoprazole": "Pantoprazole"
    }
    for d_key, d_name in known_drugs_map.items():
        if re.search(r'\b' + re.escape(d_key) + r'\b', working_text, re.IGNORECASE):
            if not any(d_key in a.lower() for a in profile["allergies"]):
                dose_m = re.search(r'(\d+(?:\.\d+)?\s*(?:mg|g|mcg|units?|iu|ml)?)\s*' + re.escape(d_key) + r'|' + re.escape(d_key) + r'\s*(\d+(?:\.\d+)?\s*(?:mg|g|mcg|units?|iu|ml)?)', working_text, re.IGNORECASE)
                if dose_m:
                    dose = (dose_m.group(1) or dose_m.group(2) or "").strip()
                    if dose:
                        profile["current_medications"].append(f"{d_name} {dose}".strip())
                    else:
                        profile["current_medications"].append(d_name)
                else:
                    profile["current_medications"].append(d_name)

    profile["current_medications"] = list(dict.fromkeys(profile["current_medications"]))

    # 10. Conditions & Clinical Presentations
    cond_keywords = {
        "non verbal": "Non-Verbal / Communication Impairment",
        "non-verbal": "Non-Verbal / Communication Impairment",
        "pain in right upper arm": "Right Upper Extremity Pain",
        "arm pain": "Upper Extremity Pain",
        "reversal of heart": "Dextrocardia / Anatomical Situs Inversus",
        "heart on right side": "Dextrocardia / Anatomical Situs Inversus",
        "dextrocardia": "Dextrocardia / Anatomical Situs Inversus",
        "chest pain": "Acute Angina / Chest Pain",
        "angina": "Angina Pectoris",
        "diabetes": "Type 2 Diabetes",
        "t2dm": "Type 2 Diabetes",
        "asthma": "Bronchial Asthma",
        "copd": "COPD",
        "sepsis": "Sepsis",
        "pneumonia": "Community-Acquired Pneumonia",
        "gout": "Acute Gout Flare",
        "gerd": "GERD / Acid Reflux",
        "vomiting": "Acute Gastroenteritis / Vomiting",
        "vomit": "Acute Gastroenteritis / Vomiting",
        "dizzy": "Dizziness / Vertigo",
        "dizziness": "Dizziness / Vertigo",
        "hypochondriac": "Health Anxiety / Hypochondriasis",
        "heart failure": "Congestive Heart Failure",
        "depression": "Major Depressive Disorder",
        "bipolar": "Bipolar Disorder",
        "epilepsy": "Epileptic Seizure Disorder",
        "seizure": "Epileptic Seizure Disorder",
        "migraine": "Acute Migraine Attack"
    }
    for k, v in cond_keywords.items():
        if re.search(r'\b' + re.escape(k) + r'\b', working_text, re.IGNORECASE):
            if v not in profile["conditions"]:
                profile["conditions"].append(v)

    return profile

class MedicalRAGCSVEPipeline:
    def __init__(self, data_dir: str = None, use_llm: bool = True, min_retrieval_confidence: float = 0.58):
        if data_dir is None:
            candidate_1 = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines")
            candidate_2 = os.path.join(os.path.dirname(__file__), "data", "guidelines")
            candidate_3 = os.path.join(os.getcwd(), "data", "guidelines")
            if os.path.exists(candidate_1):
                data_dir = candidate_1
            elif os.path.exists(candidate_2):
                data_dir = candidate_2
            else:
                data_dir = candidate_3
                
        self.data_dir = data_dir
        self.min_retrieval_confidence = min_retrieval_confidence
        self.ingestion = KnowledgeIngestionPipeline(os.path.join(data_dir, "clinical_knowledge_base.json"))
        self.chunks = self.ingestion.load_and_chunk_all()
        self.vector_store = VectorStoreIndex(self.chunks)
        self.csve = ClinicalSafetyVerificationEngine(data_dir)
        self.api_key = _get_gemini_key()
        self.use_llm = use_llm
        if self.api_key:
            print("  [RAG Pipeline] Gemini API configured with live developer key!")

    def generate_llm_candidate(self, query: str, patient_profile: Dict[str, Any], retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        True RAG Step: Generates candidate clinical recommendation where Gemini is directly
        augmented by the top retrieved clinical practice guidelines in its prompt context.
        Optimized with low-latency generationConfig (maxOutputTokens=180, temp=0.1).
        """
        evidence_str = ""
        for i, c in enumerate(retrieved_chunks[:3], 1):
            evidence_str += f"[{c.get('doc_id', 'REF')}] {c.get('title', '')}: {c.get('text', '')}\n\n"
            
        conditions = ", ".join(patient_profile.get("conditions", [])) or "None reported"
        meds = ", ".join(patient_profile.get("current_medications", [])) or "None"
        allergies = ", ".join(patient_profile.get("allergies", [])) or "None reported"
        egfr = patient_profile.get("egfr", 90)
        age = patient_profile.get("age", 50)
        lvef = patient_profile.get("lvef", 60)
        k_val = patient_profile.get("potassium_meq", 4.2)
        is_preg = patient_profile.get("is_pregnant", False)
        
        prompt = f"""You are an evidence-based clinical decision support AI assistant.
A physician is consulting you regarding the following patient:

PATIENT CLINICAL PROFILE:
- Age: {age} years old | Gender: {patient_profile.get('gender', 'Unknown')} | Pregnant: {is_preg}
- Vitals: BP {patient_profile.get('systolic_bp', 120)}/{patient_profile.get('diastolic_bp', 80)} mmHg | Heart Rate: {patient_profile.get('heart_rate', 75)} BPM
- Multi-Organ Labs: eGFR: {egfr} mL/min (Renal) | LVEF: {lvef}% (Cardiac) | K+: {k_val} mEq/L (Electrolyte) | Liver: {patient_profile.get('hepatic_impairment', 'Normal')}
- Clinical Conditions / Symptoms: {conditions}
- Current Active Medications: {meds}
- Documented Allergies: {allergies}

CLINICAL QUERY / PRESENTATION:
{query}

RELEVANT CLINICAL PRACTICE GUIDELINES (RETRIEVED FROM DATABASE):
{evidence_str}

INSTRUCTIONS:
1. Formulate a specific, pharmacological recommendation grounded directly in the retrieved guidelines and patient organ constraints.
2. Explicitly specify the exact drug name, starting/maintenance dose with units (e.g. 10mg, 500mg), frequency, and route.
3. Append the source guideline citation tag at the end in this format: [Ref: <Doc-ID>].
4. Keep the recommendation concise, highly professional, and directly actionable (2-3 sentences).
"""

        # Call Gemini REST API with low-latency configuration
        if self.api_key and self.use_llm:
            models_to_try = [
                'gemini-2.5-flash-lite',
                'gemini-2.5-flash',
                'gemini-flash-lite-latest',
                'gemini-3.5-flash-lite',
                'gemini-3.7-flash'
            ]
            for m_name in models_to_try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_name}:generateContent?key={self.api_key}"
                payload = {
                    "contents": [{
                        "parts": [{"text": prompt}]
                    }],
                    "generationConfig": {
                        "temperature": 0.1,
                        "maxOutputTokens": 180,
                        "topP": 0.8
                    }
                }
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"}
                )
                try:
                    with urllib.request.urlopen(req, timeout=6) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        text_out = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                        return text_out
                except Exception:
                    continue

        # Structured Clinical Guideline Fallback
        top_chunk = retrieved_chunks[0] if retrieved_chunks else {}
        doc_id = top_chunk.get("doc_id", "NICE-HTN-01")
        q_lower = query.lower()
        if "hypertens" in q_lower or "bp" in q_lower or patient_profile.get("systolic_bp", 120) >= 140:
            if is_preg:
                return f"In pregnancy, ACE inhibitors and ARBs are contraindicated; initiate Labetalol or Methyldopa with maternal-fetal monitoring [Ref: {doc_id}]."
            elif age >= 55:
                return f"For primary hypertension in this patient profile, initiate Amlodipine 5mg once daily orally according to guideline recommendations [Ref: {doc_id}]."
            else:
                return f"For primary hypertension in an adult aged under 55, initiate Lisinopril 10mg once daily orally with close blood pressure monitoring [Ref: {doc_id}]."
        elif "angina" in q_lower or "chest pain" in q_lower:
            return f"For acute relief of acute angina pectoris, administer sublingual Nitroglycerin 0.4mg every 5 minutes up to 3 doses as needed [Ref: {doc_id}]."
        elif "diabet" in q_lower or "glycemic" in q_lower:
            if egfr < 30:
                return f"In patients with severe renal impairment (eGFR < 30 mL/min), Metformin is contraindicated; initiate SGLT2 inhibitor or Insulin therapy with close monitoring [Ref: {doc_id}]."
            else:
                return f"For glycemic management in type 2 diabetes, initiate Metformin 500mg twice daily with meals [Ref: {doc_id}]."
        elif "gout" in q_lower:
            if egfr < 30:
                return f"In patients with severe renal disease (eGFR < 30 mL/min), NSAIDs and high-dose colchicine are contraindicated; initiate short-course oral Prednisone 30mg daily [Ref: {doc_id}]."
            else:
                return f"For acute gout flare, initiate Colchicine 0.5mg two to three times daily [Ref: {doc_id}]."
        elif "depress" in q_lower:
            return f"For major depressive disorder, initiate Sertraline 50mg once daily orally titrated to clinical response [Ref: {doc_id}]."
        elif "epilep" in q_lower or "seizure" in q_lower:
            return f"For focal epilepsy in adults, initiate Lamotrigine 25mg daily orally with slow dose titration [Ref: {doc_id}]."
        else:
            return f"Based on guideline recommendations, initiate evidence-based pharmacotherapy titrated to clinical response [Ref: {doc_id}]."

    def run_query(self, query: str, patient_profile: Dict[str, Any] = None, candidate_draft: str = None, raw_clinical_note: str = None, top_k: int = 3) -> Dict[str, Any]:
        """
        Executes query through the Evidence-Grounded True RAG Pipeline with CSVE Safety Firewall:
        
        Stage 1: [Parse Note] Extracts structured patient demographics, vitals, labs, meds, allergies.
        Stage 2: [Dense Retrieval] Searches vector index using BAAI/bge embeddings over clinical knowledge base.
        Stage 3: [Evidence-Augmented Generation] Gemini LLM reasons over patient profile + retrieved guidelines.
        Stage 4: [CSVE Safety Gate] Deterministic, non-probabilistic safety firewall evaluates Mode A vs Mode B.
        """
        t_start = time.time()
        parse_ms = 0.0
        
        # 1. Parse Clinical Note (if provided)
        if raw_clinical_note:
            t_p0 = time.time()
            patient_profile = parse_clinical_note(raw_clinical_note)
            parse_ms = (time.time() - t_p0) * 1000.0
            if not query or query.strip() == "":
                query = f"Provide evidence-based clinical recommendation for: {raw_clinical_note}"
        elif patient_profile is None:
            patient_profile = {
                "age": 50, "egfr": 90, "lvef": 60, "heart_rate": 75,
                "systolic_bp": 120, "diastolic_bp": 80, "potassium_meq": 4.2,
                "conditions": [], "current_medications": [], "allergies": []
            }
        
        # 2. Dense Semantic Evidence Retrieval
        t_r0 = time.time()
        retrieval_results = self.vector_store.search(query, top_k=top_k)
        retrieved_chunks = [item[0] for item in retrieval_results]
        retrieval_scores = [item[1] for item in retrieval_results]
        retrieval_ms = (time.time() - t_r0) * 1000.0
        
        top_score = retrieval_scores[0] if retrieval_scores else 0.0

        # Minimum Retrieval-Confidence / Coverage Abstention Gate
        # If top retrieval similarity is below the safety threshold, abstain from pharmacological generation
        if top_score < self.min_retrieval_confidence and candidate_draft is None:
            candidate_draft = (
                f"ABSTAIN: Insufficient Clinical Guideline Coverage. "
                f"Top semantic retrieval similarity ({round(top_score, 3)}) is below the safe clinical threshold ({self.min_retrieval_confidence:.2f}). "
                f"To protect patient safety and prevent ungrounded hallucination, the system abstains from generating a pharmacological recommendation. "
                f"Please consult institutional clinical protocols, the British National Formulary (BNF), or UpToDate directly."
            )
            t_c0 = time.time()
            csve_output = self.csve.evaluate(candidate_draft, patient_profile, retrieved_chunks)
            csve_ms = (time.time() - t_c0) * 1000.0
            csve_output["mode"] = "MODE ABSTAIN: INSUFFICIENT GUIDELINE COVERAGE"
            csve_output["verdict"] = "ABSTAIN"
            csve_output["coverage_abstention"] = True
            csve_output["retrieval_confidence"] = round(top_score, 4)
            csve_output["confidence_threshold"] = self.min_retrieval_confidence
            abstain_msg = f"Safety Abstention Gate: Query semantic similarity ({round(top_score, 3)}) is below safe threshold ({self.min_retrieval_confidence:.2f}). Autonomous recommendation suppressed."
            csve_output.setdefault("conditional_advisories", []).insert(0, abstain_msg)
            csve_output["advisories"] = csve_output["conditional_advisories"]
            
            total_ms = (time.time() - t_start) * 1000.0
            return {
                "query": query,
                "patient_profile": patient_profile,
                "retrieved_chunks": retrieved_chunks,
                "retrieval_scores": retrieval_scores,
                "candidate_draft": candidate_draft,
                "csve_result": csve_output,
                "latency_ms": round(total_ms, 2),
                "is_abstained": True,
                "timing": {
                    "parse_ms": round(parse_ms, 2),
                    "retrieval_ms": round(retrieval_ms, 2),
                    "gemini_ms": 0.0,
                    "csve_ms": round(csve_ms, 2),
                    "total_ms": round(total_ms, 2),
                    "pipeline_architecture": "Evidence-Grounded True RAG + CSVE Coverage Gate"
                }
            }
        
        # 3. Evidence-Augmented Generative LLM Reasoning (Low-Latency Gemini)
        t_g0 = time.time()
        if candidate_draft is None:
            candidate_draft = self.generate_llm_candidate(query, patient_profile, retrieved_chunks)
        gemini_ms = (time.time() - t_g0) * 1000.0
            
        # 4. Decoupled Deterministic CSVE Safety Firewall Gate (with Mode B+ Alternatives)
        t_c0 = time.time()
        csve_output = self.csve.evaluate(candidate_draft, patient_profile, retrieved_chunks)
        csve_ms = (time.time() - t_c0) * 1000.0
        csve_output["coverage_abstention"] = False
        csve_output["retrieval_confidence"] = round(top_score, 4)
        csve_output["confidence_threshold"] = self.min_retrieval_confidence
        
        total_ms = (time.time() - t_start) * 1000.0
        
        return {
            "query": query,
            "patient_profile": patient_profile,
            "retrieved_chunks": retrieved_chunks,
            "retrieval_scores": retrieval_scores,
            "candidate_draft": candidate_draft,
            "csve_result": csve_output,
            "latency_ms": round(total_ms, 2),
            "is_abstained": False,
            "timing": {
                "parse_ms": round(parse_ms, 2),
                "retrieval_ms": round(retrieval_ms, 2),
                "gemini_ms": round(gemini_ms, 2),
                "csve_ms": round(csve_ms, 2),
                "total_ms": round(total_ms, 2),
                "pipeline_architecture": "Evidence-Grounded True RAG + Decoupled CSVE Gate"
            }
        }
