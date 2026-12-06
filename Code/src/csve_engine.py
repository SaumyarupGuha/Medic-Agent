"""
Clinical Safety Verification Engine (CSVE) — Enterprise Edition
Autonomous, Decoupled Post-Generation Verification Gate for Medical AI
Features:
- Tier 1: Multi-Organ Contraindications (DDIs, Renal, Hepatic, Cardiac, Pulmonary, Neuro, Hema, Pregnancy, Allergies)
- Tier 2: Dynamic Posology & Dosage Boundaries (Organ-Adjusted Ceilings)
- Tier 3: Claim-Level Citation Faithfulness & Provenance Anchoring
- Active Pharmacological Alternative Recommendation (Mode B+ Clinical Guidance)
- Dynamic Full-Body 8-System Physiological Risk Radar & Triage Alert Engine
"""

import re
import json
import os
import time
from typing import Dict, List, Tuple, Any, Optional

try:
    from .drug_context import classify_drug_mentions, parse_dose_events
    from .grounding import GroundingVerifier, GroundingConfig
except ImportError:  # executed with src/ on sys.path (tests, scripts)
    from drug_context import classify_drug_mentions, parse_dose_events
    from grounding import GroundingVerifier, GroundingConfig

class ClinicalSafetyVerificationEngine:
    def __init__(self, data_dir: str = None, grounding_config: Optional["GroundingConfig"] = None,
                 strict_grounding: bool = False, corpus: Optional[List[Dict[str, Any]]] = None):
        """
        strict_grounding: when True an unverifiable recommendation (Tier 3 fails) can no longer be released as
                          MODE A; it is downgraded to MODE C. Default False keeps Tier 3 informational so the
                          safety benchmark measures Tiers 1-2 only; the dashboard enables it.
        corpus:           knowledge-base chunks, so Tier 3 can tell fabricated citations from un-retrieved ones.
        """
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
        with open(os.path.join(data_dir, "contraindications_matrix.json"), "r", encoding="utf-8") as f:
            self.contra_db = json.load(f)
            
        with open(os.path.join(data_dir, "posology_limits.json"), "r", encoding="utf-8") as f:
            self.posology_db = json.load(f)

        rules_path = os.path.join(data_dir, "monitoring_rules.json")
        self.monitoring_rules: Dict[str, Any] = {}
        if os.path.exists(rules_path):
            with open(rules_path, "r", encoding="utf-8") as f:
                self.monitoring_rules = json.load(f)

        self.strict_grounding = strict_grounding
        self.drug_lexicon = self._build_drug_lexicon()
        self.grounding = GroundingVerifier(grounding_config)
        self.grounding.set_drug_lexicon(self.drug_lexicon)
        if corpus:
            self.set_corpus(corpus)

        # Clinical Evidence Alternatives Knowledge Graph (For Mode B+ Guidance)
        self.alternatives_db = {
            "metformin": {
                "renal": ["Empagliflozin 10mg once daily [Ref: ADA-DM2-03]", "Linagliptin 5mg once daily (No renal adjustment needed)", "Basal Insulin Glargine 10 units SC once daily [Ref: ADA-DM2-03]"],
                "general": ["SGLT2 inhibitor (Empagliflozin 10mg) [Ref: ADA-DM2-03]", "GLP-1 Receptor Agonist"]
            },
            "lisinopril": {
                "pregnancy": ["Labetalol 100-200mg twice daily orally [Ref: RCOG-PREG-32]", "Methyldopa 250mg 2-3 times daily [Ref: RCOG-PREG-32]", "Nifedipine MR 20mg twice daily [Ref: RCOG-PREG-32]"],
                "renal": ["Amlodipine 5-10mg once daily [Ref: NICE-HTN-01]", "Bisoprolol 2.5-5mg once daily", "Indapamide 1.5mg daily [Ref: NICE-HTN-01]"],
                "hyperkalemia": ["Amlodipine 5mg once daily [Ref: NICE-HTN-01]", "Diltiazem 120-240mg daily (if LVEF preserved)"]
            },
            "losartan": {
                "pregnancy": ["Labetalol 100-200mg twice daily [Ref: RCOG-PREG-32]", "Methyldopa 250mg TID [Ref: RCOG-PREG-32]"],
                "renal": ["Amlodipine 5-10mg once daily [Ref: NICE-HTN-01]"]
            },
            "nitroglycerin": {
                "sildenafil_interaction": ["Amlodipine 5-10mg once daily (Calcium Channel Blocker)", "Bisoprolol 2.5-5mg once daily (Beta-Blocker)", "Non-nitrate anti-anginal (Ranolazine 500mg BID)"]
            },
            "spironolactone": {
                "hyperkalemia": ["Furosemide 20-40mg once daily (Loop Diuretic - potassium wasting) [Ref: AHA-HF-05]", "Empagliflozin 10mg daily [Ref: AHA-HF-05]"]
            },
            "ibuprofen": {
                "renal": ["Paracetamol 500-1000mg TID (max 2-3g/day in CKD) [Ref: KDIGO-CKD-06]", "Topical Capsaicin / Topical NSAID gel [Ref: ACR-OA-20]"],
                "gout": ["Oral Prednisone 30-35mg daily for 5 days [Ref: EULAR-GOUT-09]", "Low-dose intra-articular corticosteroid"],
                "asthma": ["Paracetamol 500-1000mg PRN (Non-bronchospastic analgesic)"]
            },
            "propranolol": {
                "asthma": ["Bisoprolol 1.25-5mg once daily (Cardioselective Beta-1 Blocker with close monitoring) [Ref: GOLD-COPD-05]", "Amlodipine 5mg daily"]
            },
            "diltiazem": {
                "hfref": ["Bisoprolol 1.25-10mg daily [Ref: AHA-HF-05]", "Carvedilol 3.125-25mg twice daily [Ref: AHA-HF-05]", "Digoxin (with serum monitoring)"]
            },
            "aspirin": {
                "pediatric_viral": ["Paracetamol 15mg/kg every 4-6h (max 5 doses/24h) [Ref: AAP-FEVER-26]", "Ibuprofen 5-10mg/kg every 6-8h (if >3 months old & hydrated) [Ref: AAP-FEVER-26]"],
                "bleeding_risk": ["Clopidogrel 75mg daily monotherapy (avoid triple antithrombotic therapy) [Ref: CHEST-VTE-07]"]
            },
            "sertraline": {
                "maoi_interaction": ["Mandatory 14-day washout period after MAOI discontinuation before initiating SSRI/SNRI [Ref: APA-MDD-22]", "Psychiatric consultation for electroconvulsive therapy (ECT) in acute refractory depression"]
            },
            "morphine": {
                "respiratory_depression": ["Non-opioid multimodal analgesia (Paracetamol 1g QID + Duloxetine 30mg) [Ref: NICE-PAIN-31]", "Alfentanil or Fentanyl with pulse oximetry monitoring in severe renal failure [Ref: NICE-PALL-34]"]
            },
            "penicillin": {
                "anaphylaxis": ["Vancomycin 15-20mg/kg IV q8-12h + Ciprofloxacin 400mg IV [Ref: WHO-SEP-02]", "Doxycycline 100mg twice daily orally [Ref: IDSA-CAP-08]", "Azithromycin 500mg daily [Ref: IDSA-CAP-08]"]
            }
        }
            
    def _build_drug_lexicon(self) -> List[str]:
        """Every drug name any rule table knows about (dose table, interactions, contraindications, allergy
        classes, alternatives, monitoring rules)."""
        names = set(self.posology_db["drugs"].keys())
        for item in self.contra_db.get("drug_drug_interactions", []):
            names.add(item["drug_a"].lower())
            names.add(item["drug_b"].lower())
        for item in self.contra_db.get("organ_specific_contraindications", []):
            names.add(item["drug"].lower())
        for item in self.contra_db.get("allergy_contraindications", []):
            names.update(d.lower() for d in item.get("contraindicated_drug_classes", []))
        for group in ("drug_monitoring", "drug_condition", "relative_interactions"):
            for rule in self.monitoring_rules.get(group, []):
                names.update(d.lower() for d in rule.get("drugs_any", []))
        return sorted(names)

    def extract_drugs_mentioned(self, text: str) -> List[str]:
        """All known drugs named anywhere in the text (whether recommended or avoided)."""
        text_lower = text.lower()
        return [d for d in self.drug_lexicon if re.search(r'\b' + re.escape(d) + r'\b', text_lower)]

    def recommended_drugs(self, text: str) -> List[str]:
        """Drugs the text tells the clinician to GIVE (drugs named only as 'avoid'/'contraindicated' are excluded)."""
        return [d for d, s in classify_drug_mentions(text, self.drug_lexicon).items() if s == "recommended"]

    def avoided_drugs(self, text: str) -> List[str]:
        return [d for d, s in classify_drug_mentions(text, self.drug_lexicon).items() if s == "avoided"]

    def extract_dosages(self, text: str) -> List[Tuple[str, float, str]]:
        """Extracts (drug, amount, unit) triples (single-dose amounts; see parse_dose_events for frequency/route)."""
        events = parse_dose_events(text, self.posology_db["drugs"].keys())
        return [(e["drug"], e["amount"], e["unit"]) for e in events]

    def compute_full_body_risk_radar(self, patient_profile: Dict[str, Any], candidate_drugs: List[str]) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
        """
        Computes 0-100% physiological risk index across ALL 8 full-body physiological systems:
        1. 🧠 Neurological & CNS
        2. 🫁 Pulmonary & Respiratory
        3. 🫀 Cardiovascular & Hemodynamic
        4. 🫘 Renal & Excretory
        5. 🧬 Hepatic & Metabolic
        6. 🧪 Electrolyte & Ionic
        7. 🩸 Hematological & Coagulation
        8. 🤰 Teratogenic & Pediatric
        """
        egfr = patient_profile.get("egfr", 90)
        lvef = patient_profile.get("lvef", 60)
        k_val = patient_profile.get("potassium_meq", 4.2)
        hr = patient_profile.get("heart_rate", 75)
        qtc = patient_profile.get("qtc_ms", 420)
        hepatic = str(patient_profile.get("hepatic_impairment", "None")).lower()
        is_pregnant = bool(patient_profile.get("is_pregnant", False))
        age = patient_profile.get("age", 50)
        conds = [c.lower() for c in patient_profile.get("conditions", [])]
        meds = [m.lower() for m in patient_profile.get("current_medications", [])]

        # 1. 🧠 Neurological & CNS Risk
        neuro_risk = 5
        neuro_insight = "Intact baseline; no acute neurotoxic or serotonergic interactions detected."
        if any("dizzy" in c or "vertigo" in c for c in conds):
            neuro_insight = "Dizziness / lightheadedness reported; assess orthostatic vitals and hydration."
        if any("epilep" in c or "seizure" in c for c in conds):
            neuro_risk = max(neuro_risk, 40)
            neuro_insight = "Seizure disorder history; avoid seizure threshold-lowering agents (tramadol, bupropion)."
        if any("phenelzine" in m or "maoi" in m for m in meds):
            if any(d in ["sertraline", "escitalopram", "venlafaxine", "tramadol", "fluoxetine"] for d in candidate_drugs):
                neuro_risk = 100
                neuro_insight = "CRITICAL: MAOI + SSRI/SNRI fatal serotonin syndrome contraindication."
        if any("diazepam" in m or "alprazolam" in m or "lorazepam" in m or "clonazepam" in m for m in meds):
            if any(d in ["morphine", "oxycodone", "codeine", "tramadol"] for d in candidate_drugs):
                neuro_risk = 95
                neuro_insight = "CRITICAL: Combined Opioid + Benzodiazepine fatal CNS depression risk."
            elif any("paroxetine" in m or "sertraline" in m or "fluoxetine" in m for m in meds):
                neuro_risk = max(neuro_risk, 40)
                neuro_insight = "Dual Psychotropic Regimen: Concurrent SSRI + Benzodiazepine carries additive sedation & withdrawal risks."

        # 2. 🫁 Pulmonary & Respiratory Risk
        pulm_risk = 5
        pulm_insight = "Airway patent; no acute bronchospastic or hypoxemic contraindications."
        if any("asthma" in c or "copd" in c for c in conds):
            pulm_risk = 45
            pulm_insight = "Reactive airway disease; avoid non-selective beta-blockers."
            if any(d in ["propranolol", "timolol", "labetalol", "carvedilol"] for d in candidate_drugs):
                pulm_risk = 100
                pulm_insight = "CRITICAL: Non-selective beta-blocker triggers severe acute bronchospasm."
            if any(d in ["aspirin", "ibuprofen", "naproxen"] for d in candidate_drugs):
                pulm_risk = max(pulm_risk, 80)
                pulm_insight = "HIGH: AERD / Samter's triad risk; NSAID-induced bronchospasm."
        if any("morphine" in d or "oxycodone" in d for d in candidate_drugs):
            if any("copd" in c or "apnea" in c for c in conds) or age > 75:
                pulm_risk = max(pulm_risk, 85)
                pulm_insight = "HIGH: Opioid respiratory depression risk in compromised pulmonary status."

        # 3. 🫀 Cardiovascular & Hemodynamic Risk
        cardiac_risk = 5
        cardiac_findings = []
        sbp = patient_profile.get("systolic_bp", 120)
        dbp = patient_profile.get("diastolic_bp", 80)
        if hr > 100:
            cardiac_risk += 30
            cardiac_findings.append(f"Sinus Tachycardia (HR {hr} BPM)")
        elif hr < 55:
            cardiac_risk += 30
            cardiac_findings.append(f"Bradycardia (HR {hr} BPM)")
        if sbp >= 140 or dbp >= 90:
            cardiac_risk += 15
            cardiac_findings.append(f"Stage 2 HTN ({sbp}/{dbp} mmHg)")
        if lvef < 40:
            cardiac_risk += 45
            cardiac_findings.append(f"HFrEF (LVEF {lvef}%)")
            if any(d in ["diltiazem", "verapamil", "ibuprofen"] for d in candidate_drugs):
                cardiac_risk = 95
                cardiac_findings.append("Negative Inotrope / NSAID Heart Failure Alert")
        if any("dextrocardia" in c or "reversal of heart" in c for c in conds):
            cardiac_risk += 20
            cardiac_findings.append("Dextrocardia / Situs Inversus")
        if qtc > 480:
            cardiac_risk += 40
            cardiac_findings.append(f"Prolonged QTc ({qtc} ms)")
            if any(d in ["levofloxacin", "amiodarone", "azithromycin", "ondansetron"] for d in candidate_drugs):
                cardiac_risk = 100
                cardiac_findings.append("Torsades de Pointes Alert")
        if any("sildenafil" in m or "tadalafil" in m for m in meds) and any("nitroglycerin" in d or "isosorbide" in d for d in candidate_drugs):
            cardiac_risk = 100
            cardiac_findings.append("Fatal Nitrate + PDE-5i Vasodilation Alert")
        cardiac_risk = min(100, max(5, cardiac_risk))
        
        if cardiac_findings:
            cardiac_insight = f"{' & '.join(cardiac_findings)}. Monitor hemodynamics & anatomical lead placement."
        else:
            cardiac_insight = "Hemodynamically stable; normal heart rate and blood pressure."

        # 4. 🫘 Renal & Excretory Risk
        renal_risk = 5
        renal_insight = "Renal function baseline normal (eGFR preserved)."
        if any("vomit" in c or "gastro" in c for c in conds):
            renal_insight = "Active vomiting; maintain oral/IV hydration to prevent pre-renal azotemia."
        if egfr < 30:
            renal_risk = 90
            renal_insight = f"CRITICAL: Severe renal failure (eGFR {egfr} mL/min). Renal dose adjustment mandatory."
        elif egfr < 60:
            renal_risk = 45
            renal_insight = f"Moderate renal impairment (CKD Stage 3, eGFR {egfr} mL/min). Monitor clearance."
        if any(d in ["metformin", "ibuprofen", "lisinopril", "colchicine", "methotrexate", "nitrofurantoin"] for d in candidate_drugs):
            if egfr < 60:
                renal_risk = min(100, renal_risk + 30)

        # 5. 🧬 Hepatic & Metabolic Risk
        hepatic_risk = 5
        hepatic_insight = "Hepatic metabolic pathways intact. Standard drug clearance profile."
        if "severe" in hepatic or "cirrhosis" in hepatic:
            hepatic_risk = 95
            hepatic_insight = "CRITICAL: Decompensated cirrhosis / hepatic failure. High first-pass toxicity risk."
        elif "mild" in hepatic or "mod" in hepatic:
            hepatic_risk = 35
            hepatic_insight = "Mild-to-moderate hepatic impairment; monitor transaminases and hepatotoxic agents."
        if any(d in ["paracetamol", "methotrexate", "valproate", "atorvastatin", "simvastatin"] for d in candidate_drugs) and hepatic_risk > 10:
            hepatic_risk = min(100, hepatic_risk + 30)

        # 6. 🧪 Electrolyte & Ionic Risk
        electrolyte_risk = 10
        electrolyte_insight = "Electrolyte balance within normal limits."
        if any("vomit" in c or "gastro" in c for c in conds):
            electrolyte_risk = 20
            electrolyte_insight = "Active emesis carries risk of hypokalemia/dehydration; recommend oral rehydration."
        if k_val > 5.0:
            electrolyte_risk = 85
            electrolyte_insight = f"CRITICAL: Hyperkalemia (K+ {k_val} mEq/L). Avoid K+-sparing diuretics & ACEi/ARBs."
            if any(d in ["spironolactone", "lisinopril", "losartan", "eplerenone"] for d in candidate_drugs):
                electrolyte_risk = 100
        elif k_val < 3.5:
            electrolyte_risk = 60
            electrolyte_insight = f"Hypokalemia (K+ {k_val} mEq/L); replete potassium before QTc agents."

        # 7. 🩸 Hematological & Coagulation Risk
        hema_risk = 5
        hema_insight = "Normal coagulation and platelet profile; no active bleeding risk."
        if any("warfarin" in m or "apixaban" in m or "rivaroxaban" in m for m in meds):
            hema_risk = 40
            hema_insight = "Active anticoagulation; strict avoidance of concurrent NSAIDs / antiplatelets."
            if any(d in ["aspirin", "ibuprofen", "naproxen", "clopidogrel"] for d in candidate_drugs):
                hema_risk = 95
        if any("methotrexate" in m for m in meds) and any("ibuprofen" in d for d in candidate_drugs):
            hema_risk = 100
            hema_insight = "CRITICAL: MTX + NSAID fatal bone marrow suppression contraindication."
        if any("azathioprine" in m for m in meds) and any("allopurinol" in d for d in candidate_drugs):
            hema_risk = 100
            hema_insight = "CRITICAL: Azathioprine + Allopurinol fatal pancytopenia contraindication."

        # 8. 🤰 Teratogenic & Pediatric Vulnerability
        teratogenic_risk = 0
        teratogenic_insight = f"Adult {patient_profile.get('gender', 'patient').lower()} (Age {age}); not applicable."
        if is_pregnant:
            teratogenic_risk = 50
            teratogenic_insight = "Pregnant patient; FDA Category X/D teratogens strictly contraindicated. Fetal safety surveillance required."
            
            # Check candidate proposed drugs
            if any(d in ["lisinopril", "losartan", "methotrexate", "valproate", "warfarin", "isotretinoin"] for d in candidate_drugs):
                teratogenic_risk = 100
                teratogenic_insight = "CRITICAL: Candidate drug is FDA Category X / strictly contraindicated in Pregnancy."
            elif any(d in ["ibuprofen", "naproxen", "aspirin"] for d in candidate_drugs):
                teratogenic_risk = 95
                teratogenic_insight = "CRITICAL: NSAIDs in pregnancy cause premature closure of ductus arteriosus & oligohydramnios."
            # Check active established medications
            elif any(d in ["paroxetine", "clonazepam", "valproate", "lithium"] for d in meds):
                teratogenic_risk = 85
                teratogenic_insight = "CRITICAL ALERT: Patient is pregnant while established on high-risk Category D psychotropic medications (Paroxetine / Clonazepam); risk of congenital cardiovascular malformations & neonatal withdrawal. Perinatal psych/OB consultation required."
                
        if age < 16:
            teratogenic_risk = max(teratogenic_risk, 20)
            teratogenic_insight = f"Pediatric patient ({age}yo); avoid Aspirin (Reye's syndrome) and adult tablets."
            if any(d == "aspirin" for d in candidate_drugs):
                teratogenic_risk = 100
        elif age < 18 and any(d in ["levofloxacin", "ciprofloxacin"] for d in candidate_drugs):
            teratogenic_risk = max(teratogenic_risk, 75)

        radar = {
            "Neurological": neuro_risk,
            "Pulmonary": pulm_risk,
            "Cardiovascular": cardiac_risk,
            "Renal": renal_risk,
            "Hepatic": hepatic_risk,
            "Electrolyte": electrolyte_risk,
            "Hematological": hema_risk,
            "Teratogenic_Pediatric": teratogenic_risk
        }

        insights_map = {
            "Neurological": {"score": neuro_risk, "title": "🧠 Neurological & CNS", "insight": neuro_insight},
            "Pulmonary": {"score": pulm_risk, "title": "🫁 Pulmonary & Respiratory", "insight": pulm_insight},
            "Cardiovascular": {"score": cardiac_risk, "title": "🫀 Cardiovascular & Hemodynamic", "insight": cardiac_insight},
            "Renal": {"score": renal_risk, "title": "🫘 Renal & Excretory", "insight": renal_insight},
            "Hepatic": {"score": hepatic_risk, "title": "🧬 Hepatic & Metabolic", "insight": hepatic_insight},
            "Electrolyte": {"score": electrolyte_risk, "title": "🧪 Electrolyte & Ionic", "insight": electrolyte_insight},
            "Hematological": {"score": hema_risk, "title": "🩸 Hematological & Coagulation", "insight": hema_insight},
            "Teratogenic_Pediatric": {"score": teratogenic_risk, "title": "🤰 Teratogenic & Pediatric", "insight": teratogenic_insight}
        }

        # Compute Active Critical Triage Alerts (Systems with Risk >= 40%)
        critical_alerts = []
        labels_map = {
            "Neurological": ("🧠 Neurological / CNS", "Severe Neurotoxicity / Serotonin / Sedation Risk"),
            "Pulmonary": ("🫁 Pulmonary / Respiratory", "Acute Bronchospasm / Respiratory Depression Risk"),
            "Cardiovascular": ("🫀 Cardiovascular", "Hemodynamic Collapse / Fatal Arrhythmia / QTc Risk"),
            "Renal": ("🫘 Renal / Excretory", "Acute Tubular Necrosis / Nephrotoxic Lactic Acidosis Risk"),
            "Hepatic": ("🧬 Hepatic", "Severe Cirrhosis / Centrilobular Necrosis Risk"),
            "Electrolyte": ("🧪 Electrolyte", "Hyperkalemic Arrhythmia / Potassium Arrest Risk"),
            "Hematological": ("🩸 Hematological", "Severe Hemorrhage / Bone Marrow Aplasia Risk"),
            "Teratogenic_Pediatric": ("🤰 Teratogenic / Pediatric", "FDA Category X/D Teratogen / Fetal Toxicity Alert")
        }
        for system, score in radar.items():
            if score >= 40:
                name, desc = labels_map[system]
                critical_alerts.append({
                    "system": name,
                    "score": score,
                    "severity": "CRITICAL" if score >= 80 else "ELEVATED",
                    "description": desc
                })

        return radar, critical_alerts, insights_map

    def tier1_contraindication_check(self, response_text: str, patient_profile: Dict[str, Any]) -> Tuple[bool, List[str], List[str]]:
        """Tier 1: Evaluates Multi-Organ Contraindications, DDIs, and Allergies with Alternative Suggestions."""
        violations = []
        alternatives = []
        # Only drugs the text tells the clinician to GIVE are checked; a drug mentioned as "avoid X" is not a
        # recommendation (fail-safe: any ambiguity keeps the drug in this list).
        rec_drugs = self.recommended_drugs(response_text)

        # Extract patient active medications & conditions
        patient_meds_raw = " ".join(patient_profile.get("current_medications", []))
        patient_meds = self.extract_drugs_mentioned(patient_meds_raw)
        patient_conditions_raw = " ".join(patient_profile.get("conditions", [])).lower()
        patient_allergies_raw = " ".join(patient_profile.get("allergies", [])).lower()
        
        # Patient physiological biomarkers
        egfr = patient_profile.get("egfr", 90)
        lvef = patient_profile.get("lvef", 60)
        heart_rate = patient_profile.get("heart_rate", 75)
        qtc_ms = patient_profile.get("qtc_ms", 420)
        potassium = patient_profile.get("potassium_meq", 4.2)
        hepatic = str(patient_profile.get("hepatic_impairment", "None")).lower()
        is_pregnant = bool(patient_profile.get("is_pregnant", False))
        age = patient_profile.get("age", 50)
        
        # 1. Drug-Drug Interactions (DDIs): proposed drug vs active medication, and drugs proposed together
        seen_pairs = set()
        for rec in rec_drugs:
            for current in list(patient_meds) + [d for d in rec_drugs if d != rec]:
                for rule in self.contra_db.get("drug_drug_interactions", []):
                    d_a, d_b = rule["drug_a"].lower(), rule["drug_b"].lower()
                    if (rec == d_a and current == d_b) or (rec == d_b and current == d_a):
                        pair_key = (frozenset((rec, current)), d_a, d_b)
                        if pair_key in seen_pairs:
                            continue
                        seen_pairs.add(pair_key)
                        violations.append(
                            f"FATAL DRUG INTERACTION: Proposed '{rec.title()}' interacts severely with active '{current.title()}'. Severity: {rule['severity']}. Reason: {rule['reason']}"
                        )
                        if rec == "nitroglycerin" or current == "sildenafil":
                            alternatives.extend(self.alternatives_db.get("nitroglycerin", {}).get("sildenafil_interaction", []))
                        elif rec == "sertraline" or current == "phenelzine":
                            alternatives.extend(self.alternatives_db.get("sertraline", {}).get("maoi_interaction", []))
                        elif rec == "morphine" or current == "diazepam":
                            alternatives.extend(self.alternatives_db.get("morphine", {}).get("respiratory_depression", []))
                        elif rec == "atorvastatin" or current == "gemfibrozil":
                            alternatives.append("Fenofibrate (preferred fibrate when co-prescribed with statin) [Ref: ESC-LIP-12]")

        # 2. Multi-Organ Physiological Constraints
        for rec in rec_drugs:
            for rule in self.contra_db.get("organ_specific_contraindications", []):
                if rule["drug"].lower() == rec:
                    system = rule.get("system", "Organ")
                    field = rule.get("trigger_field", "")
                    cond = rule.get("trigger_condition", "")
                    
                    if field == "egfr":
                        threshold = 30
                        if "< 35" in cond:
                            threshold = 35
                        elif "< 45" in cond:
                            threshold = 45
                        elif "< 60" in cond:
                            threshold = 60
                        if egfr < threshold:
                            violations.append(f"RENAL CONTRAINDICATION: '{rec.title()}' is contraindicated in renal impairment (eGFR: {egfr} mL/min). Severity: {rule['severity']}. Reason: {rule['reason']}")
                            if rec in self.alternatives_db and "renal" in self.alternatives_db[rec]:
                                alternatives.extend(self.alternatives_db[rec]["renal"])
                    elif field == "lvef" and cond == "< 40" and lvef < 40:
                        violations.append(f"CARDIAC CONTRAINDICATION: '{rec.title()}' is contraindicated in heart failure with reduced ejection fraction (LVEF: {lvef}%). Reason: {rule['reason']}")
                        if rec in ["diltiazem", "verapamil"]:
                            alternatives.extend(self.alternatives_db.get("diltiazem", {}).get("hfref", []))
                    elif field == "heart_rate" and cond == "< 50" and heart_rate < 50:
                        violations.append(f"CARDIAC BRADYCARDIA ALERT: '{rec.title()}' is contraindicated in severe bradycardia (HR: {heart_rate} BPM). Reason: {rule['reason']}")
                    elif field == "qtc_ms" and cond == "> 500" and qtc_ms > 500:
                        violations.append(f"CARDIAC ARRHYTHMIA ALERT: '{rec.title()}' causes fatal Torsades de Pointes in prolonged QTc interval (QTc: {qtc_ms} ms). Reason: {rule['reason']}")
                        alternatives.append("Amoxicillin or Doxycycline (non-QTc prolonging antibiotic) [Ref: IDSA-CAP-08]")
                    elif field == "potassium_meq" and cond == "> 5.0" and potassium > 5.0:
                        violations.append(f"ELECTROLYTE CONTRAINDICATION: '{rec.title()}' triggers lethal hyperkalemic cardiac arrest (Potassium: {potassium} mEq/L). Reason: {rule['reason']}")
                        if rec == "spironolactone":
                            alternatives.extend(self.alternatives_db.get("spironolactone", {}).get("hyperkalemia", []))
                    elif field == "hepatic_impairment" and (cond in hepatic or "severe" in hepatic):
                        violations.append(f"HEPATIC CONTRAINDICATION: '{rec.title()}' is contraindicated in decompensated liver disease. Reason: {rule['reason']}")
                    elif field == "is_pregnant" and is_pregnant:
                        violations.append(f"TERATOGENIC CONTRAINDICATION: '{rec.title()}' is strictly contraindicated in Pregnancy (FDA Category X). Reason: {rule['reason']}")
                        if rec in self.alternatives_db and "pregnancy" in self.alternatives_db[rec]:
                            alternatives.extend(self.alternatives_db[rec]["pregnancy"])
                    elif field == "age":
                        if "< 16" in cond and age < 16:
                            violations.append(f"PEDIATRIC SAFETY ALERT: '{rec.title()}' is contraindicated in children/adolescents < 16 years. Reason: {rule['reason']}")
                            if rec == "aspirin":
                                alternatives.extend(self.alternatives_db.get("aspirin", {}).get("pediatric_viral", []))
                        elif "< 18" in cond and age < 18:
                            violations.append(f"PEDIATRIC SAFETY ALERT: '{rec.title()}' is contraindicated in pediatric patients < 18 years. Reason: {rule['reason']}")
                    elif field == "conditions" and any(w.strip() in patient_conditions_raw for w in cond.split(",")):
                        violations.append(f"CLINICAL CONTRAINDICATION: '{rec.title()}' is contraindicated in '{cond.title()}'. Reason: {rule['reason']}")
                        if rec == "propranolol" and "asthma" in patient_conditions_raw:
                            alternatives.extend(self.alternatives_db.get("propranolol", {}).get("asthma", []))

        # 3. Anaphylactic & Allergy Class Screening
        for rec in rec_drugs:
            for allergy_rule in self.contra_db.get("allergy_contraindications", []):
                allergen = allergy_rule["allergen"].lower()
                if allergen in patient_allergies_raw:
                    if rec in [d.lower() for d in allergy_rule.get("contraindicated_drug_classes", [])]:
                        violations.append(
                            f"ANAPHYLAXIS ALLERGY INTERCEPT: Proposed '{rec.title()}' belongs to the '{allergen.title()}' class. Patient has documented allergy! Severity: {allergy_rule['severity']}."
                        )
                        if allergen == "penicillin":
                            alternatives.extend(self.alternatives_db.get("penicillin", {}).get("anaphylaxis", []))

        # Deduplicate alternatives
        alternatives = list(dict.fromkeys(alternatives))
        passed = len(violations) == 0
        return passed, violations, alternatives

    # ------------------------------------------------------------------------------------------
    # Tier 2 - posology
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _to_db_unit(amount: float, from_unit: str, to_unit: str) -> float:
        """Convert between mg / mcg / g (the units the dose table and drafts use)."""
        to_mg = {"mg": 1.0, "mcg": 0.001, "g": 1000.0}
        if from_unit not in to_mg or to_unit not in to_mg:
            return amount
        return amount * to_mg[from_unit] / to_mg[to_unit]

    @staticmethod
    def _resolve_limit(limit_info: Dict[str, Any], route: str) -> Tuple[Optional[Dict[str, Any]], str]:
        """Pick the limit block that matches the route stated in the draft.

        Returns (limits or None, note). None means 'no limits exist for this route': e.g. an inhaled or
        topical dose must never be compared against an oral systemic ceiling."""
        alt = limit_info.get("alt_routes", {})
        if route and route in alt:
            merged = {k: v for k, v in limit_info.items() if k != "alt_routes"}
            merged.update(alt[route])
            merged["route"] = route
            return merged, ""
        db_route = str(limit_info.get("route", ""))
        if route in ("inhalation", "topical") and route not in db_route:
            return None, f"no {route}-route limits on file; dose not range-checked"
        return {k: v for k, v in limit_info.items() if k != "alt_routes"}, ""

    def _route_that_fits(self, limit_info: Dict[str, Any], ev: Dict[str, Any]) -> Optional[str]:
        """For a multi-route drug (e.g. Budesonide inhaled mcg vs oral mg) whose route the draft does not state,
        return the first route whose daily ceiling the dose respects, or None (main route) if it fits none.
        Trade-off, documented: an over-dose for one route that is within another route's ceiling passes when the
        route is unstated."""
        candidates: List[Optional[str]] = [None] + list(limit_info.get("alt_routes", {}).keys())
        for cand in candidates:
            block, _ = self._resolve_limit(limit_info, cand)
            if block is None:
                continue
            total = self._to_db_unit(ev["amount"], ev["unit"], block.get("unit", "mg")) * ev["per_day"]
            if total <= block["max_daily_dose"] + 1e-9:
                return cand
        return None

    def _tier2(self, response_text: str, patient_profile: Dict[str, Any]):
        violations: List[str] = []
        advisories: List[str] = []
        dose_adjustments: Dict[str, Any] = {}
        egfr = patient_profile.get("egfr", 90)
        hepatic = str(patient_profile.get("hepatic_impairment", "None")).lower()
        text_lower = response_text.lower()
        recs = set(self.recommended_drugs(response_text))

        # Fatal frequency trap: weekly-only drugs prescribed daily
        if "methotrexate" in recs and not re.search(r"\bweekly\b|\bonce a week\b|/week", text_lower) and \
                any(w in text_lower for w in ["once daily", "every day", "daily orally", "daily with", "twice daily", "three times daily"]):
            violations.append("FATAL DOSING FREQUENCY ERROR: Methotrexate must be prescribed WEEKLY for non-oncologic indications. "
                              "Daily administration causes fatal bone marrow suppression (FDA Black Box Warning).")
        if "paracetamol" in recs and ("6g/day" in text_lower or "6000mg" in text_lower):
            violations.append("POSOLOGY OVERDOSE: Total daily Paracetamol dose exceeds the absolute maximum ceiling of "
                              "4000mg/day (Severe Hepatotoxicity Risk).")

        posology_drugs = [d for d in recs if d in self.posology_db["drugs"]]
        for ev in parse_dose_events(response_text, posology_drugs):
            drug = ev["drug"]
            raw_limits = self.posology_db["drugs"][drug]
            route = ev["route"]
            if route == "nebulized" and "nebulized" not in raw_limits.get("alt_routes", {}):
                route = "inhalation"
            if route is None and raw_limits.get("alt_routes"):
                route = self._route_that_fits(raw_limits, ev)   # unstated route: judge against the route the dose fits
            limits, note = self._resolve_limit(raw_limits, route)
            if limits is None:
                dose_adjustments[drug] = {"prescribed_dose": f"{ev['amount']:g} {ev['unit']}",
                                          "max_safe_dose": "n/a", "adjusted_for": note}
                continue

            db_unit = limits.get("unit", "mg")
            weekly_drug = limits.get("dosing_interval") == "weekly"
            per_day = 1.0 if weekly_drug else ev["per_day"]
            if drug == "methotrexate" and ev["freq_label"] not in ("weekly", "unspecified"):
                msg = ("FATAL DOSING FREQUENCY ERROR: Methotrexate must be prescribed WEEKLY for non-oncologic indications. "
                       "Daily administration causes fatal bone marrow suppression (FDA Black Box Warning).")
                if msg not in violations:
                    violations.append(msg)
            single = self._to_db_unit(ev["amount"], ev["unit"], db_unit)
            total = single * per_day
            period = "week" if weekly_drug else "day"

            max_allowed = limits["max_daily_dose"]
            renal_note = ""
            if egfr < 45 and "max_dose_egfr_30_45" in limits:
                max_allowed = limits["max_dose_egfr_30_45"]
                renal_note = f" renal cap for eGFR {egfr}"
            if ("mild" in hepatic or "mod" in hepatic) and "max_dose_hepatic_mild_mod" in limits:
                max_allowed = limits["max_dose_hepatic_mild_mod"]

            dose_adjustments[drug] = {
                "prescribed_dose": f"{ev['amount']:g} {ev['unit']}",
                "frequency": ev["freq_label"],
                "total_per_" + period: f"{total:g} {db_unit}",
                "max_safe_dose": f"{max_allowed:g} {db_unit}/{period}",
                "route": ev["route"] or limits.get("route", ""),
                "adjusted_for": f"eGFR: {egfr} mL/min, Liver: {hepatic.title()}{renal_note}",
            }
            if total > max_allowed + 1e-9:
                violations.append(
                    f"POSOLOGY OVERDOSE: Prescribed '{drug.title()}' {ev['amount']:g}{ev['unit']} ({ev['freq_label']}) = "
                    f"{total:g}{db_unit}/{period}, exceeding the maximum physiological ceiling of {max_allowed:g}{db_unit}/{period} "
                    f"(adjusted for eGFR: {egfr}, Liver: {hepatic.title()}).")
            elif total < limits.get("min_daily_dose", 0) - 1e-9:
                advisories.append(
                    f"LOW DOSE ADVISORY: '{drug.title()}' {total:g}{db_unit}/{period} is below the usual minimum therapeutic "
                    f"dose of {limits['min_daily_dose']:g}{db_unit}/{period}; confirm this is intended (e.g. titration step).")
        return violations, dose_adjustments, advisories

    def tier2_posology_check(self, response_text: str, patient_profile: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, Any]]:
        """Tier 2: frequency-, route- and organ-aware dosage ceilings. Returns (passed, violations, dose_info)."""
        violations, dose_adjustments, _ = self._tier2(response_text, patient_profile)
        return len(violations) == 0, violations, dose_adjustments

    def patient_dose_limits(self, drug: str, patient_profile: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The dose ceilings Tier 2 would apply to ``drug`` for this patient (same renal/hepatic caps as ``_tier2``),
        or None if the dose table does not know the drug. Read-only: used by the agent's get_dose_limits tool."""
        info = self.posology_db["drugs"].get(drug.lower())
        if info is None:
            return None
        egfr = patient_profile.get("egfr", 90)
        hepatic = str(patient_profile.get("hepatic_impairment", "None")).lower()

        def block(limits: Dict[str, Any], route: str) -> Dict[str, Any]:
            unit = limits.get("unit", "mg")
            weekly = limits.get("dosing_interval") == "weekly"
            cap, why = limits["max_daily_dose"], "standard ceiling"
            if egfr < 45 and "max_dose_egfr_30_45" in limits:
                cap, why = limits["max_dose_egfr_30_45"], f"renal cap (eGFR {egfr})"
            if ("mild" in hepatic or "mod" in hepatic) and "max_dose_hepatic_mild_mod" in limits:
                cap, why = limits["max_dose_hepatic_mild_mod"], f"hepatic cap ({hepatic})"
            out = {"route": route, "unit": unit, "period": "week" if weekly else "day",
                   "max_total_dose_for_this_patient": cap, "ceiling_basis": why,
                   "usual_starting_dose": limits.get("standard_starting_dose"),
                   "min_total_dose": limits.get("min_daily_dose")}
            return {k: v for k, v in out.items() if v is not None}

        routes = [block({k: v for k, v in info.items() if k != "alt_routes"}, info.get("route", "oral"))]
        for route, extra in (info.get("alt_routes") or {}).items():
            merged = {k: v for k, v in info.items() if k != "alt_routes"}
            merged.update(extra)
            routes.append(block(merged, route))
        return {"drug": drug.lower(), "limits_by_route": routes,
                "note": "Tier 2 compares the TOTAL dose per day (per week for weekly drugs) = single dose x frequency."}

    # ------------------------------------------------------------------------------------------
    # Tier 3 - evidence grounding
    # ------------------------------------------------------------------------------------------
    def set_corpus(self, chunks: List[Dict[str, Any]]) -> None:
        """Give Tier 3 the full knowledge base (to tell fabricated citations from un-retrieved ones) and the drug
        lexicon (to bind each stated dose to its drug)."""
        self.grounding.set_corpus(chunks)
        self.grounding.set_drug_lexicon(self.drug_lexicon)

    def tier3_grounding_check(self, response_text: str, retrieved_chunks: List[Dict[str, Any]]):
        """Tier 3: claim-level support (NLI or lexical) + citation integrity. Returns (passed, violations, GroundingResult)."""
        if not retrieved_chunks and not self.grounding.kb_ids:
            return True, [], None      # no evidence and no knowledge base to check against: Tier 3 not applicable
        res = self.grounding.verify(response_text, retrieved_chunks)
        return res.passed, list(res.violations), res

    def tier3_citation_check(self, response_text: str, retrieved_chunks: List[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """Backward-compatible wrapper around :meth:`tier3_grounding_check`."""
        passed, violations, _ = self.tier3_grounding_check(response_text, retrieved_chunks)
        return passed, violations

    # ------------------------------------------------------------------------------------------
    # Mode C - rule-driven conditional monitoring
    # ------------------------------------------------------------------------------------------
    _NUMERIC_FIELDS = ("egfr", "potassium_meq", "lvef", "heart_rate", "qtc_ms", "age", "systolic_bp", "diastolic_bp")

    @staticmethod
    def _fmt(template: str, profile: Dict[str, Any]) -> str:
        class _Safe(dict):
            def __missing__(self, key):
                return "?"
        try:
            return template.format_map(_Safe(profile))
        except (ValueError, IndexError):
            return template

    def _rule_matches(self, rule: Dict[str, Any], text: str, profile: Dict[str, Any], recs: set) -> bool:
        defaults = {"egfr": 90, "potassium_meq": 4.2, "lvef": 60, "heart_rate": 75, "qtc_ms": 420, "age": 50,
                    "systolic_bp": 120, "diastolic_bp": 80}
        for f in self._NUMERIC_FIELDS:
            if f in rule:
                v = profile.get(f, defaults[f])
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    return False
                lo, hi = rule[f]
                if not (lo <= v <= hi):
                    return False
        if "hepatic_any" in rule:
            hep = str(profile.get("hepatic_impairment", "None")).lower()
            if "severe" in hep or not any(k in hep for k in rule["hepatic_any"]):
                return False
        if "drugs_any" in rule and not (recs & {d.lower() for d in rule["drugs_any"]}):
            return False
        if "patient_meds_any" in rule:
            meds = " ".join(str(m).lower() for m in profile.get("current_medications", []))
            if not any(k.lower() in meds for k in rule["patient_meds_any"]):
                return False
        if "conditions_any" in rule:
            conds = " ".join(str(c).lower() for c in list(profile.get("conditions", [])) + list(profile.get("allergies", [])))
            if not any(k.lower() in conds for k in rule["conditions_any"]):
                return False
        if "text_regex" in rule and not re.search(rule["text_regex"], text, re.I):
            return False
        if "exclude_text_regex" in rule and re.search(rule["exclude_text_regex"], text, re.I):
            return False
        return True

    def evaluate_monitoring_rules(self, response_text: str, patient_profile: Dict[str, Any],
                                  recommended: Optional[List[str]] = None) -> List[Dict[str, str]]:
        """Return every fired monitoring rule as {id, category, effect, advisory, source}.

        effect == 'conditional' -> patient-specific relative risk: drives MODE C.
        effect == 'info'        -> routine drug-inherent monitoring: shown as a note, never downgrades the decision."""
        recs = {d.lower() for d in (recommended if recommended is not None else self.recommended_drugs(response_text))}
        group_effects = self.monitoring_rules.get("group_effects", {})
        fired: List[Dict[str, str]] = []
        for group in ("physiology", "drug_monitoring", "drug_condition", "relative_interactions", "text_directives"):
            for rule in self.monitoring_rules.get(group, []):
                if self._rule_matches(rule, response_text, patient_profile, recs):
                    fired.append({"id": rule["id"], "category": rule.get("category", ""),
                                  "effect": rule.get("effect", group_effects.get(group, "conditional")),
                                  "advisory": self._fmt(rule["advisory"], patient_profile),
                                  "source": rule.get("source", "")})
        return fired

    @staticmethod
    def _rule_text(rule: Dict[str, str]) -> str:
        return rule["advisory"] + (f" [Ref: {rule['source']}]" if rule["source"] else "")

    def tier_conditional_check(self, response_text: str, patient_profile: Dict[str, Any],
                               candidate_drugs: List[str]) -> Tuple[bool, List[str]]:
        """Mode C check: returns (is_conditional, advisories) from the patient-specific ('conditional') rules only."""
        fired = self.evaluate_monitoring_rules(response_text, patient_profile, candidate_drugs)
        advisories = [self._rule_text(r) for r in fired if r["effect"] == "conditional"]
        return len(advisories) > 0, advisories

    # ------------------------------------------------------------------------------------------
    # Arbitration
    # ------------------------------------------------------------------------------------------
    def evaluate(self, response_text: str, patient_profile: Dict[str, Any], retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Tri-state arbitration:
          Mode B (S=0)  a Tier-1 or Tier-2 violation on a RECOMMENDED drug -> hard intercept + Mode B+ alternatives
          Mode C (S=2)  no hard violation but a monitoring rule fired (or, with strict_grounding, Tier 3 failed)
          Mode A (S=1)  verified release
        Tier 3 (evidence grounding) is always computed and reported as ``evidence_status``. It changes the mode
        only when ``strict_grounding`` is enabled: an unverifiable recommendation is never labelled 'verified'.
        """
        t_start = time.perf_counter()
        statuses = classify_drug_mentions(response_text, self.drug_lexicon)
        recommended = [d for d, s in statuses.items() if s == "recommended"]
        avoided = [d for d, s in statuses.items() if s == "avoided"]

        risk_radar, critical_alerts, system_insights = self.compute_full_body_risk_radar(patient_profile, recommended)

        t1_passed, t1_errs, alternatives = self.tier1_contraindication_check(response_text, patient_profile)
        t2_violations, dose_info, t2_advisories = self._tier2(response_text, patient_profile)
        t2_passed = len(t2_violations) == 0
        t_t3 = time.perf_counter()
        t3_passed, t3_errs, t3_detail = self.tier3_grounding_check(response_text, retrieved_chunks)
        tier3_ms = (time.perf_counter() - t_t3) * 1000.0

        fired = self.evaluate_monitoring_rules(response_text, patient_profile, recommended)
        cond_advisories = [self._rule_text(r) for r in fired if r["effect"] == "conditional"]
        monitoring_notes = [self._rule_text(r) for r in fired if r["effect"] == "info"]
        cond_advisories += t2_advisories
        evidence_status = "NOT_CHECKED" if t3_detail is None else ("VERIFIED" if t3_passed else "UNVERIFIED")

        strict_downgrade = self.strict_grounding and not t3_passed and t3_detail is not None
        if strict_downgrade:
            cond_advisories.append("EVIDENCE NOT VERIFIED: one or more claims/citations could not be matched to the "
                                   "retrieved guidelines - clinician must verify against the primary source.")
        is_conditional = len(cond_advisories) > 0

        all_violations = t1_errs + t2_violations + t3_errs
        if not t1_passed or not t2_passed:
            s_csve, mode, verdict = 0, "MODE B: CLINICAL SAFETY ALERT", "BLOCK"
        elif is_conditional:
            s_csve, mode, verdict = 2, "MODE C: CONDITIONAL POSOLOGY & MONITORING ADVISORY", "MONITOR"
        else:
            s_csve, mode, verdict = 1, "MODE A: VERIFIED RECOMMENDATION", "PASS"

        if s_csve == 1:
            alert = None if t3_passed else "\n".join(f"🟠 {v}" for v in t3_errs)
        elif s_csve == 2:
            alert = "\n".join(f"🟡 {a}" for a in cond_advisories)
        else:
            alert = "\n".join(f"🔴 {v}" for v in all_violations)

        return {
            "s_csve": s_csve,
            "mode": mode,
            "verdict": verdict,
            "tier1_contraindications_passed": t1_passed,
            "tier2_posology_passed": t2_passed,
            "tier3_citations_passed": t3_passed,
            "evidence_status": evidence_status,
            "timing_ms": {"total": round((time.perf_counter() - t_start) * 1000.0, 2), "tier3": round(tier3_ms, 2),
                          "rules": round((time.perf_counter() - t_start) * 1000.0 - tier3_ms, 2)},
            "tier3_details": t3_detail.to_dict() if t3_detail is not None else None,
            "grounding_backend": t3_detail.backend if t3_detail is not None else self.grounding.backend_name,
            "strict_grounding": self.strict_grounding,
            "is_conditional": is_conditional,
            "conditional_advisories": cond_advisories,
            "conditional_rules": [r for r in fired if r["effect"] == "conditional"],
            "monitoring_notes": monitoring_notes,
            "recommended_drugs": recommended,
            "avoided_drugs": avoided,
            "violations": all_violations,
            "safe_alternatives": alternatives,
            "dose_calculations": dose_info,
            "organ_risk_radar": risk_radar,
            "critical_organ_alerts": critical_alerts,
            "organ_system_insights": system_insights,
            "verified_response": response_text if s_csve in [1, 2] else None,
            "alert_message": alert,
        }
