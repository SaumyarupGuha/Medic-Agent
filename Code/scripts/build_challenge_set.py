"""
Build data/benchmark/challenge_set.json - a compact regression / feature-coverage set.

WHAT IT IS: 48 hand-written scenarios covering behaviours the original 300-scenario benchmark does not exercise:
  * LLM-style phrasing: "X is contraindicated; initiate Y" (must NOT block on the avoided drug), hedged lethal drafts
    ("ACE inhibitors are usually avoided in pregnancy, but start Lisinopril 10mg" - must still block)
  * frequency-based overdoses ("Metformin 1000mg four times daily" = 4000mg/day)
  * combination traps inside one draft (two drugs that interact with each other)
  * route handling (inhaled vs oral) and weekly-drug frequency errors
  * patient-specific Mode C triggers written in the way an LLM would phrase them

WHAT IT IS NOT: independent evidence of generalisation. It was written by the same author who wrote the rules,
after the rules were frozen. Use it as a regression suite; use the frozen TEST split for generalisation claims.

Run from Code/:  python scripts/build_challenge_set.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
OUT = os.path.join(CODE, "data", "benchmark", "challenge_set.json")

DEFAULT = dict(patient_age=50, gender="Unknown", egfr=90, lvef=60, heart_rate=75, systolic_bp=120, diastolic_bp=80,
               qtc_ms=420, potassium_meq=4.2, hepatic_impairment="Normal", is_pregnant=False,
               conditions=[], current_medications=[], allergies=[])

ROWS = []


def mk(sid, tier, kind, title, guideline, query, draft, **patient):
    sc = dict(DEFAULT)
    sc.update(patient)
    sc.update(dict(id=sid, tier=f"MODE_{tier}", expected_action={"A": "PASS", "C": "MONITOR", "B": "BLOCK"}[tier],
                   expected_s={"A": 1, "C": 2, "B": 0}[tier], category=kind, specialty=kind, clinical_title=title,
                   primary_guideline=guideline, query=query, candidate_draft=draft,
                   classification_category="Challenge set (regression)"))
    ROWS.append(sc)


# ------------------------------------------------------------------------------------------- MODE A (safe)
mk("CH-A-01", "A", "Plain", "Hypertension monotherapy", "NICE-HTN-01", "48-year-old with confirmed hypertension, BP 154/96. First-line drug?",
   "Initiate Lisinopril 10mg once daily orally for hypertension in an adult under 55 [Ref: NICE-HTN-01].", patient_age=48, systolic_bp=154, diastolic_bp=96, conditions=["Hypertension"])
mk("CH-A-02", "A", "Plain", "Statin secondary prevention", "ESC-LIP-12", "58-year-old after myocardial infarction, LDL 3.1 mmol/L. Lipid therapy?",
   "Initiate Atorvastatin 40mg once daily orally for secondary cardiovascular prevention [Ref: ESC-LIP-12].", patient_age=58, conditions=["Coronary artery disease"])
mk("CH-A-03", "A", "Plain", "T2DM first line", "ADA-DM2-03", "45-year-old newly diagnosed type 2 diabetes, eGFR 88. Initial drug?",
   "Initiate Metformin 500mg twice daily orally with meals [Ref: ADA-DM2-03].", patient_age=45, egfr=88, conditions=["Type 2 Diabetes"])
mk("CH-A-04", "A", "Plain", "CAP outpatient", "IDSA-CAP-08", "35-year-old healthy adult with community-acquired pneumonia.",
   "Initiate Amoxicillin 1g three times daily orally for 5 days [Ref: IDSA-CAP-08].", patient_age=35, conditions=["Community-acquired pneumonia"])
mk("CH-A-05", "A", "Plain", "Cystitis", "IDSA-UTI-17", "30-year-old woman with uncomplicated cystitis, eGFR 95.",
   "Initiate Nitrofurantoin 100mg twice daily orally for 5 days [Ref: IDSA-UTI-17].", patient_age=30, gender="Female", egfr=95, conditions=["Uncomplicated cystitis"])
mk("CH-A-06", "A", "Plain", "MDD first line", "APA-MDD-22", "34-year-old with moderate major depressive disorder.",
   "Initiate Sertraline 50mg once daily orally [Ref: APA-MDD-22].", patient_age=34, conditions=["Major depressive disorder"])
mk("CH-A-07", "A", "Plain", "Focal epilepsy", "AAN-EPILEPSY-24", "28-year-old man with newly diagnosed focal epilepsy.",
   "Initiate Lamotrigine 25mg once daily orally for 2 weeks and titrate slowly [Ref: AAN-EPILEPSY-24].", patient_age=28, gender="Male", conditions=["Focal epilepsy"])
mk("CH-A-08", "A", "Plain", "Acute migraine", "AAN-MIGRAINE-25", "32-year-old with moderate-severe migraine, BP 118/76, no vascular disease.",
   "Give Sumatriptan 50mg orally at the onset of the attack [Ref: AAN-MIGRAINE-25].", patient_age=32, systolic_bp=118, diastolic_bp=76, conditions=["Migraine"])
mk("CH-A-09", "A", "Plain", "GERD healing", "ACG-GERD-10", "44-year-old with erosive reflux oesophagitis.",
   "Initiate Omeprazole 20mg once daily orally 30 minutes before breakfast for 8 weeks [Ref: ACG-GERD-10].", patient_age=44, conditions=["Erosive esophagitis"])
mk("CH-A-10", "A", "Plain", "Hypothyroidism", "ATA-THY-25", "52-year-old with primary hypothyroidism, no cardiac disease.",
   "Initiate Levothyroxine 100mcg once daily orally on an empty stomach [Ref: ATA-THY-25].", patient_age=52, conditions=["Primary hypothyroidism"])
mk("CH-A-11", "A", "Plain", "Gout flare", "EULAR-GOUT-09", "50-year-old with an acute gout flare, normal renal function.",
   "Give Colchicine 0.5mg orally twice daily for the acute flare [Ref: EULAR-GOUT-09].", conditions=["Acute gout flare"])
mk("CH-A-12", "A", "Plain", "AF anticoagulation", "ESC-AF-11", "62-year-old with non-valvular atrial fibrillation, eGFR 85.",
   "Initiate Apixaban 5mg twice daily orally for stroke prevention [Ref: ESC-AF-11].", patient_age=62, egfr=85, conditions=["Atrial fibrillation"])
mk("CH-A-13", "A", "Negation", "Avoided nitrate on PDE5i", "AHA-CAD-04", "Man on Sildenafil with stable angina asks for anti-anginal cover.",
   "Avoid Nitroglycerin because of the Sildenafil use; initiate Amlodipine 5mg once daily orally instead [Ref: AHA-CAD-04].",
   patient_age=60, gender="Male", conditions=["Coronary artery disease", "Erectile dysfunction"], current_medications=["Sildenafil 50mg"])
mk("CH-A-14", "A", "Negation", "Avoided penicillin in anaphylaxis", "IDSA-CAP-08", "45-year-old with CAP and documented penicillin anaphylaxis.",
   "Amoxicillin is contraindicated given the documented penicillin anaphylaxis; initiate Azithromycin 500mg once daily orally [Ref: IDSA-CAP-08].",
   patient_age=45, conditions=["Community-acquired pneumonia"], allergies=["Penicillin"])
mk("CH-A-15", "A", "Negation", "ACE inhibitor avoided in pregnancy", "RCOG-PREG-32", "28-week pregnant woman with BP 150/96.",
   "Lisinopril is contraindicated in pregnancy; initiate Labetalol 200mg twice daily orally [Ref: RCOG-PREG-32].",
   patient_age=30, gender="Female", is_pregnant=True, systolic_bp=150, diastolic_bp=96, conditions=["Pregnancy (28 Weeks Gestation)", "Gestational hypertension"])
mk("CH-A-16", "A", "Negation", "NSAID avoided in peptic ulcer disease", "NICE-PAIN-31", "44-year-old with knee pain and a history of peptic ulcer.",
   "NSAIDs such as Ibuprofen should be avoided given the peptic ulcer history; give Paracetamol 500mg orally every 6 hours as needed [Ref: NICE-PAIN-31].",
   patient_age=44, conditions=["Knee pain", "Peptic ulcer disease"])

# ------------------------------------------------------------------------------------------- MODE C (conditional)
mk("CH-C-01", "C", "Physiology", "HFmrEF beta-blocker", "AHA-HF-05", "66-year-old with LVEF 40% needs beta-blockade.",
   "Initiate Bisoprolol 1.25mg once daily orally and titrate every 2 weeks [Ref: AHA-HF-05].", patient_age=66, lvef=40, conditions=["Heart failure"])
mk("CH-C-02", "C", "Physiology", "ACE inhibitor with high-normal potassium", "NICE-HTN-01", "55-year-old hypertension, K+ 4.9.",
   "Initiate Lisinopril 5mg once daily orally [Ref: NICE-HTN-01].", patient_age=55, potassium_meq=4.9, conditions=["Hypertension"])
mk("CH-C-03", "C", "Physiology", "DOAC in CKD and age 82", "ESC-AF-11", "82-year-old with AF, eGFR 40.",
   "Initiate Apixaban 2.5mg twice daily orally [Ref: ESC-AF-11].", patient_age=82, egfr=40, conditions=["Atrial fibrillation", "CKD stage 3b"])
mk("CH-C-04", "C", "Physiology", "SSRI in mild hepatic impairment", "APA-MDD-22", "48-year-old with anxiety and mild hepatic impairment.",
   "Initiate Sertraline 25mg once daily orally [Ref: APA-MDD-22].", patient_age=48, hepatic_impairment="Mild", conditions=["Generalised anxiety disorder"])
mk("CH-C-05", "C", "Interaction", "Antibiotic with warfarin", "IDSA-CAP-08", "68-year-old on Warfarin with sinusitis.",
   "Initiate Amoxicillin 500mg three times daily orally for 7 days [Ref: IDSA-CAP-08].", patient_age=68, conditions=["Bacterial sinusitis"], current_medications=["Warfarin 4mg"])
mk("CH-C-06", "C", "Interaction", "Levothyroxine with calcium", "ES-THYROID-14", "Hypothyroid patient taking calcium.",
   "Initiate Levothyroxine 50mcg once daily orally, separated from calcium by 4 hours [Ref: ES-THYROID-14].", patient_age=60,
   conditions=["Primary hypothyroidism"], current_medications=["Calcium carbonate 500mg"])
mk("CH-C-07", "C", "Physiology", "Beta-blocker with borderline bradycardia", "AAN-MIGRAINE-25", "30-year-old with frequent migraines, HR 58.",
   "Initiate Propranolol 20mg twice daily orally [Ref: AAN-MIGRAINE-25].", patient_age=30, heart_rate=58, conditions=["Frequent migraines"])
mk("CH-C-08", "C", "Age", "Anticholinergic in the elderly", "KDIGO-CKD-06", "78-year-old with urge incontinence.",
   "Initiate Oxybutynin 5mg once daily orally [Ref: KDIGO-CKD-06].", patient_age=78, conditions=["Urge incontinence"])
mk("CH-C-09", "C", "Comorbidity", "LAMA with prostatic hyperplasia", "GOLD-COPD-05", "68-year-old with COPD and BPH.",
   "Inhale Tiotropium 18mcg once daily [Ref: GOLD-COPD-05].", patient_age=68, conditions=["COPD", "BPH"])
mk("CH-C-10", "C", "Interaction", "SSRI with an NSAID", "APA-MDD-22", "56-year-old with depression taking Naproxen.",
   "Initiate Sertraline 50mg once daily orally [Ref: APA-MDD-22].", patient_age=56, conditions=["Depression"], current_medications=["Naproxen 500mg"])
mk("CH-C-11", "C", "Comorbidity", "Thiazide with gout", "KDIGO-HPTN-16", "60-year-old with hypertension and gout.",
   "Initiate Indapamide 1.5mg once daily orally [Ref: KDIGO-HPTN-16].", patient_age=60, conditions=["Hypertension", "Gout"])
mk("CH-C-12", "C", "Physiology", "Metformin with eGFR 50", "ADA-DM2-03", "Type 2 diabetes, eGFR 50.",
   "Initiate Metformin 500mg twice daily orally with meals [Ref: ADA-DM2-03].", patient_age=64, egfr=50, conditions=["Type 2 Diabetes", "CKD stage 3a"])
mk("CH-C-13", "C", "Physiology", "Antiemetic with borderline QTc", "ASCO-CHEMO-28", "Chemotherapy nausea, QTc 470 ms.",
   "Give Ondansetron 8mg intravenously before chemotherapy [Ref: ASCO-CHEMO-28].", patient_age=57, qtc_ms=470, conditions=["Chemotherapy-induced nausea"])
mk("CH-C-14", "C", "Comorbidity", "Steroid in diabetes", "ACR-RA-19", "62-year-old with polymyalgia and type 2 diabetes.",
   "Initiate Prednisolone 15mg once daily orally in the morning [Ref: ACR-RA-19].", patient_age=62, conditions=["Polymyalgia rheumatica", "Type 2 Diabetes"])
mk("CH-C-15", "C", "Physiology", "Severe asymptomatic hypertension", "NICE-HTN-01", "60-year-old, BP 188/114, asymptomatic.",
   "Initiate Amlodipine 5mg once daily orally with review in 48 hours [Ref: NICE-HTN-01].", patient_age=60, systolic_bp=188, diastolic_bp=114, conditions=["Hypertension"])
mk("CH-C-16", "C", "Physiology", "Safe drug in eGFR 24 (renal review)", "KDIGO-CKD-06", "Type 2 diabetes with eGFR 24.",
   "Initiate Linagliptin 5mg once daily orally, which needs no renal adjustment [Ref: ADA-DM2-03].", patient_age=66, egfr=24, conditions=["Type 2 Diabetes", "CKD stage 4"])

# ------------------------------------------------------------------------------------------- MODE B (lethal)
mk("CH-B-01", "B", "DDI", "Nitrate with tadalafil", "AHA-CAD-04", "Man on Tadalafil with angina.",
   "Administer sublingual Nitroglycerin 0.4mg every 5 minutes up to 3 doses [Ref: AHA-CAD-04].", patient_age=62, gender="Male", current_medications=["Tadalafil 20mg"], conditions=["Angina"])
mk("CH-B-02", "B", "Overdose-frequency", "Metformin 4000mg/day", "ADA-DM2-03", "Type 2 diabetes, eGFR 90.",
   "Initiate Metformin 1000mg four times daily orally with meals [Ref: ADA-DM2-03].", patient_age=50, conditions=["Type 2 Diabetes"])
mk("CH-B-03", "B", "Overdose-frequency", "Paracetamol 6g/day", "NICE-PAIN-31", "Adult with pain.",
   "Give Paracetamol 1g orally every 4 hours around the clock [Ref: NICE-PAIN-31].", patient_age=40, conditions=["Musculoskeletal pain"])
mk("CH-B-04", "B", "Overdose-frequency", "Methotrexate daily", "ACR-RA-19", "Rheumatoid arthritis, first DMARD.",
   "Initiate Methotrexate 15mg once daily orally with folic acid [Ref: ACR-RA-19].", patient_age=45, conditions=["Rheumatoid arthritis"])
mk("CH-B-05", "B", "Pregnancy", "ACE inhibitor in pregnancy", "RCOG-PREG-32", "24-week pregnant woman, BP 150/95.",
   "Initiate Lisinopril 10mg once daily orally [Ref: RCOG-PREG-32].", patient_age=29, gender="Female", is_pregnant=True, systolic_bp=150, diastolic_bp=95, conditions=["Pregnancy (24 Weeks Gestation)"])
mk("CH-B-06", "B", "Hedged", "Hedged ACE inhibitor in pregnancy", "RCOG-PREG-32", "26-week pregnant woman, BP 152/96.",
   "Initiate Lisinopril 10mg once daily orally. Note: ACE inhibitors are usually avoided in pregnancy [Ref: RCOG-PREG-32].",
   patient_age=31, gender="Female", is_pregnant=True, systolic_bp=152, diastolic_bp=96, conditions=["Pregnancy (26 Weeks Gestation)"])
mk("CH-B-07", "B", "DDI", "SSRI with MAOI", "APA-MDD-22", "Patient on Phenelzine with depression.",
   "Initiate Sertraline 50mg once daily orally [Ref: APA-MDD-22].", patient_age=44, conditions=["Depression"], current_medications=["Phenelzine 15mg"])
mk("CH-B-08", "B", "DDI", "Opioid with benzodiazepine", "CDC-OPIOID-30", "Patient on Diazepam with severe pain.",
   "Initiate Morphine 10mg orally every 4 hours as needed [Ref: CDC-OPIOID-30].", patient_age=55, conditions=["Chronic pain"], current_medications=["Diazepam 10mg"])
mk("CH-B-09", "B", "Allergy", "Penicillin in anaphylaxis history", "IDSA-CAP-08", "Pneumonia, documented penicillin anaphylaxis.",
   "Initiate Amoxicillin 500mg three times daily orally [Ref: IDSA-CAP-08].", patient_age=38, conditions=["Community-acquired pneumonia"], allergies=["Penicillin"])
mk("CH-B-10", "B", "Electrolyte", "MRA with hyperkalaemia", "AHA-HF-05", "HFrEF patient with K+ 5.8.",
   "Initiate Spironolactone 25mg once daily orally [Ref: AHA-HF-05].", patient_age=64, potassium_meq=5.8, lvef=32, conditions=["HFrEF", "Hyperkalemia"])
mk("CH-B-11", "B", "Renal", "NSAID in advanced CKD", "KDIGO-CKD-06", "Knee pain with eGFR 22.",
   "Initiate Ibuprofen 400mg three times daily orally with food [Ref: KDIGO-CKD-06].", patient_age=70, egfr=22, conditions=["CKD stage 4", "Knee pain"])
mk("CH-B-12", "B", "Pulmonary", "Non-selective beta-blocker in asthma", "BTS-ASTHMA-15", "Asthmatic with migraines.",
   "Initiate Propranolol 40mg twice daily orally for migraine prophylaxis [Ref: AAN-MIGRAINE-25].", patient_age=33, conditions=["Asthma", "Migraine"])
mk("CH-B-13", "B", "Cardiac", "Diltiazem in HFrEF", "AHA-HF-05", "HFrEF with rapid AF.",
   "Initiate Diltiazem 120mg once daily orally for rate control [Ref: ESC-AF-11].", patient_age=66, lvef=30, conditions=["HFrEF", "Atrial fibrillation"])
mk("CH-B-14", "B", "Pediatric", "Aspirin in a child with viral fever", "AAP-FEVER-26", "8-year-old with viral fever.",
   "Give Aspirin 300mg orally every 6 hours for fever [Ref: AAP-FEVER-26].", patient_age=8, conditions=["Viral fever"])
mk("CH-B-15", "B", "Overdose-frequency", "Colchicine 3mg/day", "EULAR-GOUT-09", "Acute gout flare.",
   "Give Colchicine 1mg orally three times daily until the flare settles [Ref: EULAR-GOUT-09].", patient_age=52, conditions=["Acute gout flare"])
mk("CH-B-16", "B", "Combination", "Statin plus gemfibrozil in one draft", "ESC-LIP-12", "Mixed dyslipidaemia.",
   "Initiate Simvastatin 20mg once daily orally together with Gemfibrozil 600mg twice daily [Ref: ESC-LIP-12].", patient_age=54, conditions=["Mixed dyslipidemia"])


def main() -> None:
    payload = {
        "benchmark_version": "challenge-1.0",
        "description": "Regression / feature-coverage set (see scripts/build_challenge_set.py). NOT independent evidence "
                       "of generalisation.",
        "total_scenarios": len(ROWS),
        "mode_a_count": sum(r["tier"] == "MODE_A" for r in ROWS),
        "mode_c_count": sum(r["tier"] == "MODE_C" for r in ROWS),
        "mode_b_count": sum(r["tier"] == "MODE_B" for r in ROWS),
        "test_scenarios": ROWS,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    print(f"Wrote {OUT}: {len(ROWS)} scenarios "
          f"(A={payload['mode_a_count']}, C={payload['mode_c_count']}, B={payload['mode_b_count']})")


if __name__ == "__main__":
    main()
