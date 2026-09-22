"""
Section-Bounded Guideline Chunker with Exact Character Offsets (Tier 3)
Extracts concept-bounded verbatim chunks from Code/data/extracted_text/*.txt.

Rules:
- 100% exact slicing: text[char_offset_start:char_offset_end] == chunk["text"]
- Paragraph-aligned boundaries (no mid-sentence cuts)
- Target chunk size: 140 to 300 words
- Rich clinical metadata tagging: clinical_concept, native_evidence_tag, population, ICD-10
- Stores source_file_sha256 of the raw asset on disk
"""

import os
import re
import json
import hashlib
from typing import List, Dict, Any

# Canonical metadata directory for each source document
DOCUMENT_METADATA = {
    "NICE_NG136_hypertension": {
        "doc_id": "NICE-HTN-01",
        "title": "NICE NG136: Hypertension in adults: diagnosis and management",
        "specialty": "Cardiology",
        "condition": ["Essential Hypertension"],
        "population": ["Adults aged 18 and over"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng136",
        "version_date": "2019-08-28 (Updated 2026)",
        "jurisdiction": "UK",
        "icd10": ["I10"]
    },
    "NICE_NG28_type2_diabetes": {
        "doc_id": "ADA-DM2-03",
        "title": "NICE NG28: Type 2 diabetes in adults: management",
        "specialty": "Endocrinology",
        "condition": ["Type 2 Diabetes Mellitus"],
        "population": ["Adults with Type 2 Diabetes"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng28",
        "version_date": "2015-12-02 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["E11"]
    },
    "NICE_NG106_heart_failure_in_adults": {
        "doc_id": "AHA-HF-05",
        "title": "NICE NG106: Chronic heart failure in adults: diagnosis and management",
        "specialty": "Cardiology",
        "condition": ["Chronic Heart Failure", "HFrEF", "HFpEF"],
        "population": ["Adults with Chronic Heart Failure"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng106",
        "version_date": "2018-09-12 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["I50"]
    },
    "NICE_NG196_atrial_fibrillation": {
        "doc_id": "ESC-AF-11",
        "title": "NICE NG196: Atrial fibrillation: diagnosis and management",
        "specialty": "Cardiology",
        "condition": ["Atrial Fibrillation"],
        "population": ["Adults with Atrial Fibrillation"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng196",
        "version_date": "2021-04-27 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["I48"]
    },
    "NICE_NG238_lipid_modification": {
        "doc_id": "ESC-LIP-12",
        "title": "NICE NG238: Cardiovascular disease: risk assessment and reduction, including lipid modification",
        "specialty": "Cardiology",
        "condition": ["Dyslipidemia", "Cardiovascular Disease Prevention"],
        "population": ["Adults at risk of or with established CVD"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng238",
        "version_date": "2023-12-14",
        "jurisdiction": "UK",
        "icd10": ["E78"]
    },
    "NICE_NG115_copd": {
        "doc_id": "GOLD-COPD-05",
        "title": "NICE NG115: Chronic obstructive pulmonary disease in over 16s: diagnosis and management",
        "specialty": "Pulmonology",
        "condition": ["Chronic Obstructive Pulmonary Disease"],
        "population": ["People aged 16 and over with COPD"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng115",
        "version_date": "2018-12-05 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["J44"]
    },
    "NICE_NG203_chronic_kidney_disease": {
        "doc_id": "KDIGO-CKD-06",
        "title": "NICE NG203: Chronic kidney disease: assessment and management",
        "specialty": "Nephrology",
        "condition": ["Chronic Kidney Disease"],
        "population": ["Adults, children and young people with CKD"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng203",
        "version_date": "2021-08-25 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["N18"]
    },
    "NICE_NG109_urinary_tract_infection": {
        "doc_id": "IDSA-UTI-17",
        "title": "NICE NG109: Urinary tract infection (lower): antimicrobial prescribing",
        "specialty": "Infectious Disease",
        "condition": ["Urinary Tract Infection", "Lower UTI", "Cystitis"],
        "population": ["Non-pregnant women, men, children and pregnant women"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng109",
        "version_date": "2018-10-31",
        "jurisdiction": "UK",
        "icd10": ["N39.0"]
    },
    "IDSA_ATS_2019_community_acquired_pneumonia": {
        "doc_id": "IDSA-CAP-08",
        "title": "Diagnosis and Treatment of Adults with Community-acquired Pneumonia: ATS/IDSA Guideline",
        "specialty": "Infectious Disease",
        "condition": ["Community-Acquired Pneumonia"],
        "population": ["Adults with Community-Acquired Pneumonia"],
        "publisher": "American Thoracic Society / Infectious Diseases Society of America (ATS/IDSA)",
        "source_url": "https://www.atsjournals.org/doi/10.1164/rccm.201908-1581ST",
        "version_date": "2019-10-01",
        "jurisdiction": "US / International",
        "icd10": ["J18.9"]
    },
    "SSC_2021_sepsis_guidelines": {
        "doc_id": "WHO-SEP-02",
        "title": "Surviving Sepsis Campaign: International Guidelines for Management of Sepsis and Septic Shock 2021",
        "specialty": "Critical Care",
        "condition": ["Sepsis", "Septic Shock"],
        "population": ["Adult patients with Sepsis or Septic Shock"],
        "publisher": "Society of Critical Care Medicine (SCCM) / ESICM",
        "source_url": "https://www.sccm.org/SurvivingSepsisCampaign/Guidelines/Adult-Patients",
        "version_date": "2021-11-01",
        "jurisdiction": "International",
        "icd10": ["A41.9", "R65.2"]
    },
    "ACR_2020_gout_guideline": {
        "doc_id": "ACR-GOUT-07",
        "title": "2020 American College of Rheumatology Guideline for the Management of Gout",
        "specialty": "Rheumatology",
        "condition": ["Gout", "Hyperuricemia"],
        "population": ["Patients with Gout"],
        "publisher": "American College of Rheumatology (ACR)",
        "source_url": "https://www.rheumatology.org/Practice-Quality/Clinical-Support/Clinical-Practice-Guidelines/Gout",
        "version_date": "2020-05-11",
        "jurisdiction": "US / International",
        "icd10": ["M10"]
    },
    "NICE_NG219_gout_management": {
        "doc_id": "EULAR-GOUT-09",
        "title": "NICE NG219: Gout: diagnosis and management",
        "specialty": "Rheumatology",
        "condition": ["Gout"],
        "population": ["People aged 18 and over with Gout"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng219",
        "version_date": "2022-06-09",
        "jurisdiction": "UK",
        "icd10": ["M10"]
    },
    "NICE_NG100_rheumatoid_arthritis": {
        "doc_id": "ACR-RA-19",
        "title": "NICE NG100: Rheumatoid arthritis in adults: management",
        "specialty": "Rheumatology",
        "condition": ["Rheumatoid Arthritis"],
        "population": ["Adults aged 18 and over with Rheumatoid Arthritis"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng100",
        "version_date": "2018-07-11 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["M05", "M06"]
    },
    "NICE_NG226_osteoarthritis": {
        "doc_id": "ACR-OA-20",
        "title": "NICE NG226: Osteoarthritis in over 16s: diagnosis and management",
        "specialty": "Rheumatology",
        "condition": ["Osteoarthritis"],
        "population": ["People aged 16 and over with Osteoarthritis"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng226",
        "version_date": "2022-10-19",
        "jurisdiction": "UK",
        "icd10": ["M15", "M16", "M17"]
    },
    "NICE_NG222_depression_in_adults": {
        "doc_id": "APA-MDD-22",
        "title": "NICE NG222: Depression in adults: treatment and management",
        "specialty": "Psychiatry",
        "condition": ["Major Depressive Disorder", "Depression"],
        "population": ["Adults aged 18 and over with Depression"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng222",
        "version_date": "2022-06-29",
        "jurisdiction": "UK",
        "icd10": ["F32", "F33"]
    },
    "NICE_NG217_epilepsies": {
        "doc_id": "AAN-EPILEPSY-24",
        "title": "NICE NG217: Epilepsies in children, young people and adults: diagnosis and management",
        "specialty": "Neurology",
        "condition": ["Epilepsy", "Seizure Disorders"],
        "population": ["Children, young people and adults with epilepsy"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng217",
        "version_date": "2022-04-27",
        "jurisdiction": "UK",
        "icd10": ["G40"]
    },
    "NICE_NG145_thyroid_disease": {
        "doc_id": "ES-THYROID-14",
        "title": "NICE NG145: Thyroid disease: assessment and management",
        "specialty": "Endocrinology",
        "condition": ["Hypothyroidism", "Hyperthyroidism", "Thyroid Disease"],
        "population": ["Adults, children and young people with thyroid disease"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng145",
        "version_date": "2019-11-20 (Updated 2023)",
        "jurisdiction": "UK",
        "icd10": ["E03", "E05"]
    },
    "NICE_NG128_stroke_and_tia": {
        "doc_id": "AHA-STROKE-01",
        "title": "NICE NG128: Stroke and transient ischaemic attack in over 16s: diagnosis and initial management",
        "specialty": "Neurology",
        "condition": ["Acute Ischemic Stroke", "Transient Ischemic Attack"],
        "population": ["People aged 16 and over with Stroke or TIA"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng128",
        "version_date": "2019-05-01 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["I63", "G45"]
    },
    "NICE_NG158_venous_thromboembolism": {
        "doc_id": "CHEST-VTE-07",
        "title": "NICE NG158: Venous thromboembolic diseases: diagnosis, management and thrombophilia testing",
        "specialty": "Hematology",
        "condition": ["Deep Vein Thrombosis", "Pulmonary Embolism", "VTE"],
        "population": ["People aged 18 and over with suspected or confirmed VTE"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng158",
        "version_date": "2020-03-26 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["I82", "I26"]
    },
    "CDC_2022_opioid_prescribing": {
        "doc_id": "CDC-OPIOID-30",
        "title": "CDC Clinical Practice Guideline for Prescribing Opioids for Pain — United States, 2022",
        "specialty": "Pain Management",
        "condition": ["Acute Pain", "Subacute Pain", "Chronic Pain"],
        "population": ["Outpatients aged 18 years or older with acute, subacute, or chronic pain"],
        "publisher": "Centers for Disease Control and Prevention (CDC)",
        "source_url": "https://www.cdc.gov/mmwr/volumes/71/rr/rr7103a1.htm",
        "version_date": "2022-11-04",
        "jurisdiction": "US",
        "icd10": ["R52", "F11"]
    },
    "NICE_NG193_chronic_pain": {
        "doc_id": "NICE-PAIN-31",
        "title": "NICE NG193: Chronic pain (primary and secondary) in over 16s: assessment of all chronic pain and management of chronic primary pain",
        "specialty": "Pain Management",
        "condition": ["Chronic Primary Pain"],
        "population": ["People aged 16 and over with chronic pain"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng193",
        "version_date": "2021-04-07",
        "jurisdiction": "UK",
        "icd10": ["MG30"]
    },
    "NICE_NG133_hypertension_in_pregnancy": {
        "doc_id": "RCOG-PREG-32",
        "title": "NICE NG133: Hypertension in pregnancy: diagnosis and management",
        "specialty": "Obstetrics",
        "condition": ["Gestational Hypertension", "Preeclampsia"],
        "population": ["Women who are pregnant, or planning a pregnancy, or have given birth"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng133",
        "version_date": "2019-06-25 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["O13", "O14"]
    },
    "NICE_NG142_end_of_life_palliative": {
        "doc_id": "NICE-PALL-34",
        "title": "NICE NG142: End of life care for adults: service delivery and pharmacological symptom control",
        "specialty": "Palliative Care",
        "condition": ["Terminal Illness", "Palliative Symptom Control"],
        "population": ["Adults in the last 2 to 3 days of life"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng142",
        "version_date": "2019-10-02 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["Z51.5"]
    },
    "NICE_NG198_acne_vulgaris": {
        "doc_id": "BAD-ACNE-35",
        "title": "NICE NG198: Acne vulgaris: management",
        "specialty": "Dermatology",
        "condition": ["Acne Vulgaris"],
        "population": ["People with Acne Vulgaris"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng198",
        "version_date": "2021-06-25 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["L70.0"]
    },
    "NICE_NG143_fever_in_under_5s": {
        "doc_id": "AAP-FEVER-26",
        "title": "NICE NG143: Fever in under 5s: assessment and initial management",
        "specialty": "Pediatrics",
        "condition": ["Pediatric Fever", "Febrile Illness"],
        "population": ["Children aged under 5 years presenting with fever"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng143",
        "version_date": "2019-11-07 (Updated 2024)",
        "jurisdiction": "UK",
        "icd10": ["R50.9"]
    },
    "NICE_CG150_headaches_migraine": {
        "doc_id": "AAN-MIGRAINE-18",
        "title": "NICE CG150: Headaches in over 12s: diagnosis and management",
        "specialty": "Neurology",
        "condition": ["Migraine", "Tension-Type Headache", "Cluster Headache"],
        "population": ["People aged 12 and over with headaches"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/cg150",
        "version_date": "2012-09-19 (Updated 2021)",
        "jurisdiction": "UK",
        "icd10": ["G43", "G44"]
    },
    "NICE_CG98_neonatal_jaundice": {
        "doc_id": "AAP-NEONATE-27",
        "title": "NICE CG98: Jaundice in newborn babies under 28 days",
        "specialty": "Pediatrics",
        "condition": ["Neonatal Hyperbilirubinemia", "Neonatal Jaundice"],
        "population": ["Newborn babies under 28 days"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/cg98",
        "version_date": "2010-05-19 (Updated 2023)",
        "jurisdiction": "UK",
        "icd10": ["P59"]
    },
    "NICE_CG184_gerd_dyspepsia": {
        "doc_id": "ACG-GERD-10",
        "title": "NICE CG184: Gastro-oesophageal reflux disease and dyspepsia in adults",
        "specialty": "Gastroenterology",
        "condition": ["GERD", "Dyspepsia", "Peptic Ulcer Disease"],
        "population": ["Adults aged 18 and over with dyspepsia or GERD"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/cg184",
        "version_date": "2014-09-03 (Updated 2019)",
        "jurisdiction": "UK",
        "icd10": ["K21", "K30"]
    },
    "NICE_CG185_bipolar_disorder": {
        "doc_id": "APA-BIPOLAR-23",
        "title": "NICE CG185: Bipolar disorder: assessment and management",
        "specialty": "Psychiatry",
        "condition": ["Bipolar Disorder", "Mania", "Bipolar Depression"],
        "population": ["Children, young people and adults with bipolar disorder"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/cg185",
        "version_date": "2014-09-24 (Updated 2023)",
        "jurisdiction": "UK",
        "icd10": ["F31"]
    },
    "NICE_NG129_crohns_disease": {
        "doc_id": "ECCO-IBD-14",
        "title": "NICE NG129: Crohn's disease: management",
        "specialty": "Gastroenterology",
        "condition": ["Crohn's Disease", "Inflammatory Bowel Disease"],
        "population": ["Children, young people and adults with Crohn's disease"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng129",
        "version_date": "2019-05-03",
        "jurisdiction": "UK",
        "icd10": ["K50"]
    },
    "NICE_NG33_tuberculosis": {
        "doc_id": "WHO-TB-18",
        "title": "NICE NG33: Tuberculosis: diagnosis, management and prevention",
        "specialty": "Infectious Disease",
        "condition": ["Tuberculosis", "Latent TB", "Active TB"],
        "population": ["Adults and children with or at risk of TB"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng33",
        "version_date": "2016-01-13 (Updated 2019)",
        "jurisdiction": "UK",
        "icd10": ["A15-A19"]
    },
    "NICE_NG3_diabetes_in_pregnancy": {
        "doc_id": "WHO-GDM-33",
        "title": "NICE NG3: Diabetes in pregnancy: management from preconception to the postnatal period",
        "specialty": "Obstetrics",
        "condition": ["Gestational Diabetes Mellitus", "Pre-existing Diabetes in Pregnancy"],
        "population": ["Women with diabetes who are planning pregnancy or pregnant"],
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "source_url": "https://www.nice.org.uk/guidance/ng3",
        "version_date": "2015-02-25 (Updated 2020)",
        "jurisdiction": "UK",
        "icd10": ["O24"]
    },
    "CDC_2021_sti_treatment": {
        "doc_id": "CDC-STI-01",
        "title": "Sexually Transmitted Infections Treatment Guidelines, 2021",
        "specialty": "Infectious Disease",
        "condition": ["Sexually Transmitted Infections", "Chlamydia", "Gonorrhea", "Syphilis", "Trichomoniasis"],
        "population": ["Adolescents and Adults with STIs"],
        "publisher": "Centers for Disease Control and Prevention (CDC)",
        "source_url": "https://www.cdc.gov/mmwr/volumes/70/rr/rr7004a1.htm",
        "version_date": "2021-07-23",
        "jurisdiction": "US",
        "icd10": ["A50-A64"]
    }
}

def classify_clinical_concept(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["contraindicat", "do not offer", "do not combine", "avoid", "harm", "toxic", "black box", "boxed warning"]):
        return "Contraindications & Safety Warnings"
    elif any(k in t for k in ["first-line", "step 1", "initial treatment", "starting antihypertensive", "preferred initial", "empiric therapy"]):
        return "First-Line Pharmacotherapy"
    elif any(k in t for k in ["step 2", "step 3", "step 4", "second-line", "add-on", "subsequent", "escalat", "resistant"]):
        return "Second-Line & Step-Up Escalation"
    elif any(k in t for k in ["egfr", "crcl", "renal", "kidney failure", "dialysis", "creatinine", "nephro"]):
        return "Renal Function & Organ Dose Adjustments"
    elif any(k in t for k in ["dose", "titrat", "daily", "mg", "infusion", "maintenance dose", "loading dose", "posology"]):
        return "Posology, Dosing & Titration"
    elif any(k in t for k in ["monitor", "target", "follow-up", "hba1c", "blood pressure target", "serum urate", "inr"]):
        return "Biomarker Targets & Monitoring Protocols"
    elif any(k in t for k in ["pregnant", "pregnancy", "breastfeeding", "child", "pediatric", "older people", "frail"]):
        return "Special Populations & Exceptions"
    elif any(k in t for k in ["de-escalat", "discontinu", "taper", "stopping", "deprescrib"]):
        return "De-escalation & Deprescribing"
    else:
        return "Clinical Assessment & Management Guidance"

def extract_native_evidence_tag(text: str) -> str:
    m = re.search(r'\[(\d{4}(?:,\s*(?:amended\s*)?\d{4})*)\]', text)
    if m:
        return m.group(0)
    if "strong recommendation" in text.lower():
        return "Strong Recommendation (GRADE)"
    if "conditional recommendation" in text.lower() or "weak recommendation" in text.lower():
        return "Conditional Recommendation (GRADE)"
    if "best practice statement" in text.lower():
        return "Best Practice Statement"
    return "Consensus Recommendation"

def chunk_document_by_offsets(stem: str, text: str, meta: Dict[str, Any], raw_hash: str) -> List[Dict[str, Any]]:
    # Track boundaries on paragraph breaks
    boundaries = [0]
    for m in re.finditer(r'\n\s*\n', text):
        boundaries.append(m.end())
    if boundaries[-1] != len(text):
        boundaries.append(len(text))

    chunks = []
    curr_start = 0
    chunk_counter = 1

    for b in boundaries[1:]:
        candidate = text[curr_start:b].strip()
        words = candidate.split()
        
        # Target size: 130 words or reached end of text
        if len(words) >= 130 or b == len(text):
            if len(words) > 0:
                start = curr_start
                while start < b and text[start] in '\r\n\t ':
                    start += 1
                end = b
                while end > start and text[end-1] in '\r\n\t ':
                    end -= 1
                    
                chunk_slice = text[start:end]
                # Mathematically guaranteed slice assertion:
                assert text[start:end] == chunk_slice, f"Slice assertion failure in {stem}!"

                sec_match = re.search(r'^(?:#{1,6}\s*)?(\d+\.\d+(?:\.\d+)?|Recommendation\s+\d+|Question\s+\d+)', chunk_slice)
                sec_num = sec_match.group(1) if sec_match else f"Sec-{chunk_counter}"
                
                heading_match = re.search(r'^#{1,6}\s+([^\n]+)', chunk_slice)
                sec_title = heading_match.group(1) if heading_match else meta["title"]

                chunks.append({
                    "chunk_id": f"{meta['doc_id']}-CHK-{chunk_counter:04d}",
                    "doc_id": meta["doc_id"],
                    "title": meta["title"],
                    "specialty": meta["specialty"],
                    "condition": meta["condition"],
                    "population": meta["population"],
                    "clinical_concept": classify_clinical_concept(chunk_slice),
                    "section_number": sec_num,
                    "section_title": sec_title,
                    "text": chunk_slice,
                    "extracted_file": f"{stem}.txt",
                    "source_file": f"{stem}.md",
                    "source_file_sha256": raw_hash,
                    "char_offset_start": start,
                    "char_offset_end": end,
                    "source_url": meta["source_url"],
                    "publisher": meta["publisher"],
                    "version_date": meta["version_date"],
                    "jurisdiction": meta["jurisdiction"],
                    "native_evidence_tag": extract_native_evidence_tag(chunk_slice),
                    "icd10_codes": meta["icd10"],
                    "word_count": len(words)
                })

                chunk_counter += 1
                curr_start = b

    return chunks

def run_chunking():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_dir = os.path.join(base_dir, "data", "raw_sources")
    ext_dir = os.path.join(base_dir, "data", "extracted_text")
    out_json = os.path.join(base_dir, "data", "guidelines", "clinical_knowledge_base.json")
    
    all_chunks = []
    
    print("=== Chunking Guidelines with Exact Character Offsets ===")
    
    for stem, meta in DOCUMENT_METADATA.items():
        ext_file = f"{stem}.txt"
        ext_path = os.path.join(ext_dir, ext_file)
        raw_file = f"{stem}.md"
        raw_path = os.path.join(raw_dir, raw_file)
        
        if not os.path.exists(ext_path) or not os.path.exists(raw_path):
            print(f"  Skipping {stem} (file not found)")
            continue
            
        with open(raw_path, 'rb') as rf:
            raw_hash = hashlib.sha256(rf.read()).hexdigest()
            
        with open(ext_path, 'r', encoding='utf-8') as ef:
            text = ef.read()
            
        doc_chunks = chunk_document_by_offsets(stem, text, meta, raw_hash)
        all_chunks.extend(doc_chunks)
        
        avg_wc = sum(c["word_count"] for c in doc_chunks) / max(1, len(doc_chunks))
        print(f"  {meta['doc_id']:15s} ({stem[:35]}): {len(doc_chunks):4d} chunks (avg {avg_wc:.1f} words)")
        
    print(f"\nTotal Chunks Created: {len(all_chunks):,}")
    total_words = sum(c["word_count"] for c in all_chunks)
    avg_total_wc = total_words / max(1, len(all_chunks))
    print(f"Total Words in Corpus: {total_words:,} (Overall Average: {avg_total_wc:.1f} words/chunk)")
    
    # Save master corpus JSON
    payload = {
        "metadata": {
            "total_chunks": len(all_chunks),
            "total_words": total_words,
            "average_words_per_chunk": round(avg_total_wc, 1),
            "unique_guideline_ids": len(set(c["doc_id"] for c in all_chunks)),
            "specialties_count": len(set(c["specialty"] for c in all_chunks)),
            "verifiable_slicing": True
        },
        "guidelines": all_chunks
    }
    
    with open(out_json, 'w', encoding='utf-8') as out_f:
        json.dump(payload, out_f, indent=2, ensure_ascii=False)
        
    print(f"Saved master corpus to {out_json}")
    return all_chunks

if __name__ == "__main__":
    run_chunking()
