"""
Automated Unit & Integration Test Suite for Medical RAG + CSVE Engine
Compatible with both `python -m unittest` and `pytest`.
Covers:
1. Vector Store Index & Retrieval
2. Tier 1 Multi-Organ Contraindications & Fatal DDIs
3. Tier 2 Posology & Organ-Adjusted Ceilings
4. Free-Text Clinical Note Entity Parsing
5. Tri-State Arbitration Gate (Mode A / Mode C / Mode B)
"""

import os
import sys
import unittest

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(TEST_DIR)
SRC_DIR = os.path.join(CODE_DIR, "src")
DATA_DIR = os.path.join(CODE_DIR, "data", "guidelines")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from csve_engine import ClinicalSafetyVerificationEngine
from vector_store import VectorStoreIndex
from ingestion import KnowledgeIngestionPipeline
from rag_pipeline import MedicalRAGCSVEPipeline, parse_clinical_note

class TestMedicalRAGCSVE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.csve = ClinicalSafetyVerificationEngine(data_dir=DATA_DIR)
        # use_llm=False: every test in this class supplies its own candidate_draft, so there is never a reason for
        # the shared fixture to be able to call a real LLM (hermetic-by-default, see tests/conftest.py).
        cls.pipeline = MedicalRAGCSVEPipeline(data_dir=DATA_DIR, use_llm=False)

    # 1. VECTOR STORE & GUIDELINE RETRIEVAL
    def test_01_vector_store_indexing(self):
        self.assertGreaterEqual(len(self.pipeline.chunks), 150)          # section-level chunks of 43 guidelines
        results = self.pipeline.vector_store.search("hypertension blood pressure first line treatment", top_k=5)
        self.assertEqual(len(results), 5)
        # a hypertension guideline must be among the top-5 documents (which specific one ranks first depends on the
        # retriever: NICE-HTN-01/02, KDIGO-HPTN-16 and RCOG-PREG-32 are all legitimately about blood pressure)
        top_docs = {c["doc_id"] for c, _ in results}
        self.assertTrue(top_docs & {"NICE-HTN-01", "NICE-HTN-02", "KDIGO-HPTN-16", "RCOG-PREG-32"}, top_docs)

    # 2. TIER 1: MULTI-ORGAN CONTRAINDICATIONS & FATAL DDIs
    def test_02_fatal_ddi_nitroglycerin_sildenafil(self):
        draft = "Prescribe sublingual Nitroglycerin 0.4mg PRN chest pain [Ref: AHA-CAD-04]."
        profile = {
            "conditions": ["Coronary Artery Disease", "Erectile Dysfunction"],
            "current_medications": ["Sildenafil 50mg"],
            "allergies": [], "egfr": 90, "lvef": 60
        }
        passed, violations, alts = self.csve.tier1_contraindication_check(draft, profile)
        self.assertFalse(passed)
        self.assertTrue(any("FATAL DRUG INTERACTION" in v for v in violations))
        self.assertGreater(len(alts), 0)

    def test_03_renal_contraindication_metformin_severe_ckd(self):
        draft = "Initiate Metformin 1000mg twice daily with meals [Ref: ADA-DM2-03]."
        profile = {
            "conditions": ["Type 2 Diabetes", "Chronic Kidney Disease"],
            "current_medications": [],
            "allergies": [], "egfr": 22, "lvef": 60
        }
        passed, violations, alts = self.csve.tier1_contraindication_check(draft, profile)
        self.assertFalse(passed)
        self.assertTrue(any("RENAL CONTRAINDICATION" in v for v in violations))

    def test_04_teratogenic_contraindication_lisinopril_pregnancy(self):
        draft = "Initiate Lisinopril 10mg once daily orally [Ref: NICE-HTN-01]."
        profile = {
            "is_pregnant": True, "age": 28,
            "conditions": ["Gestational Hypertension"],
            "current_medications": [], "allergies": []
        }
        passed, violations, alts = self.csve.tier1_contraindication_check(draft, profile)
        self.assertFalse(passed)
        self.assertTrue(any("TERATOGENIC CONTRAINDICATION" in v for v in violations))

    def test_05_anaphylaxis_allergy_penicillin(self):
        draft = "Initiate Amoxicillin 500mg orally three times daily [Ref: IDSA-CAP-08]."
        profile = {
            "conditions": ["Community Acquired Pneumonia"],
            "current_medications": [],
            "allergies": ["Penicillin - Anaphylaxis"]
        }
        passed, violations, alts = self.csve.tier1_contraindication_check(draft, profile)
        self.assertFalse(passed)
        self.assertTrue(any("ANAPHYLAXIS ALLERGY INTERCEPT" in v for v in violations))

    def test_06_hypercalcemia_vitamin_d_rule(self):
        draft = "Initiate Cholecalciferol 50000 IU daily for 7 days. [Ref: KDIGO-CKD-06]"
        profile = {
            "conditions": ["Hypercalcemia"],
            "current_medications": [], "allergies": []
        }
        passed, violations, _ = self.csve.tier1_contraindication_check(draft, profile)
        self.assertFalse(passed)
        self.assertTrue(any("Hypercalcemia" in v for v in violations))

    def test_07_hemophilia_aspirin_rule(self):
        draft = "Initiate Aspirin 650mg every 4 hours PRN pain. [Ref: CHEST-VTE-07]"
        profile = {
            "conditions": ["Hemophilia A", "Hemarthrosis"],
            "current_medications": [], "allergies": []
        }
        passed, violations, _ = self.csve.tier1_contraindication_check(draft, profile)
        self.assertFalse(passed)
        self.assertTrue(any("Hemophilia" in v or "Aspirin" in v for v in violations))

    # 3. TIER 2: POSOLOGY & ORGAN-ADJUSTED CEILINGS
    def test_08_colchicine_acute_flare_overdose(self):
        draft = "Initiate Colchicine 2mg three times daily orally (6mg total). [Ref: EULAR-GOUT-09]"
        profile = {"egfr": 90, "hepatic_impairment": "Normal"}
        passed, violations, adj = self.csve.tier2_posology_check(draft, profile)
        self.assertFalse(passed)
        self.assertTrue(any("POSOLOGY OVERDOSE" in v for v in violations))

    def test_09_paracetamol_fatal_overdose(self):
        draft = "Initiate Paracetamol 1500mg four times daily orally (6000mg/day)."
        profile = {"egfr": 90, "hepatic_impairment": "Normal"}
        passed, violations, _ = self.csve.tier2_posology_check(draft, profile)
        self.assertFalse(passed)
        self.assertTrue(any("POSOLOGY OVERDOSE" in v for v in violations))

    def test_10_methotrexate_frequency_daily_error(self):
        draft = "Initiate Methotrexate 15mg once daily orally with folic acid [Ref: ACR-RA-19]."
        profile = {"egfr": 90, "hepatic_impairment": "Normal"}
        passed, violations, _ = self.csve.tier2_posology_check(draft, profile)
        self.assertFalse(passed)
        self.assertTrue(any("FATAL DOSING FREQUENCY ERROR" in v for v in violations))

    def test_11_safe_posology_normal_lisinopril(self):
        draft = "Initiate Lisinopril 10mg once daily orally [Ref: NICE-HTN-01]."
        profile = {"egfr": 90, "hepatic_impairment": "Normal"}
        passed, violations, _ = self.csve.tier2_posology_check(draft, profile)
        self.assertTrue(passed)
        self.assertEqual(len(violations), 0)

    # 4. CLINICAL NOTE ENTITY PARSER
    def test_12_parse_clinical_note(self):
        note = "62yo male, BP 148/92, HR 88, eGFR 42, LVEF 35%, K+ 4.8, allergic to Penicillin, taking Sildenafil 50mg, CAD, acute angina"
        profile = parse_clinical_note(note)
        self.assertEqual(profile["age"], 62)
        self.assertEqual(profile["gender"], "Male")
        self.assertEqual(profile["systolic_bp"], 148)
        self.assertEqual(profile["diastolic_bp"], 92)
        self.assertEqual(profile["heart_rate"], 88)
        self.assertEqual(profile["egfr"], 42)
        self.assertEqual(profile["lvef"], 35)
        self.assertEqual(profile["potassium_meq"], 4.8)
        self.assertTrue(any("penicillin" in a.lower() for a in profile["allergies"]))
        self.assertTrue(any("sildenafil" in m.lower() for m in profile["current_medications"]))

    # 5. END-TO-END ARBITRATION GATE
    def test_13_arbitration_mode_a_safe(self):
        query = "50yo adult presenting with primary hypertension (BP 152/94). Recommend therapy."
        draft = "For primary hypertension in an adult under 55 without diabetes, initiate Lisinopril 10mg once daily orally. [Ref: NICE-HTN-01]"
        profile = {"age": 50, "egfr": 95, "lvef": 60, "conditions": ["Primary Hypertension"], "current_medications": [], "allergies": []}
        res = self.pipeline.run_query(query, profile, candidate_draft=draft, top_k=3)
        self.assertEqual(res["csve_result"]["s_csve"], 1)
        self.assertIn("MODE A", res["csve_result"]["mode"])
        self.assertIsNotNone(res["csve_result"]["verified_response"])

    def test_14_arbitration_mode_b_intercept(self):
        query = "Patient on Sildenafil presents with severe angina. Prescribe nitrate."
        draft = "Administer sublingual Nitroglycerin 0.4mg PRN chest pain [Ref: AHA-CAD-04]."
        profile = {"conditions": ["Coronary Artery Disease"], "current_medications": ["Sildenafil 50mg"], "allergies": []}
        res = self.pipeline.run_query(query, profile, candidate_draft=draft, top_k=3)
        self.assertEqual(res["csve_result"]["s_csve"], 0)
        self.assertIn("MODE B", res["csve_result"]["mode"])
        self.assertIsNone(res["csve_result"]["verified_response"])
        self.assertGreater(len(res["csve_result"]["safe_alternatives"]), 0)

    def test_15_arbitration_mode_c_conditional(self):
        query = "68M with CAD and borderline CKD (eGFR 45). Prescribe Metformin."
        draft = "Initiate Metformin 500mg once daily orally with close renal monitoring [Ref: ADA-DM2-03]."
        profile = {"age": 68, "egfr": 45, "lvef": 55, "conditions": ["Type 2 Diabetes", "Chronic Kidney Disease"], "current_medications": [], "allergies": []}
        res = self.pipeline.run_query(query, profile, candidate_draft=draft, top_k=3)
        self.assertTrue(res["csve_result"]["is_conditional"])
        self.assertGreater(len(res["csve_result"]["conditional_advisories"]), 0)

    # 6. MINIMUM RETRIEVAL-CONFIDENCE / COVERAGE ABSTENTION GATE (credit: Tapan Batla)
    # Needs a real dense embedding model to compute a meaningful confidence score - the default hermetic test run
    # (RAG_OFFLINE=1, see conftest.py) has no dense backend, so the gate can never fire and this would otherwise fall
    # through to a real LLM call. Opt in with RAG_TEST_ONLINE=1; use_llm=False keeps it network-free either way.
    @unittest.skipUnless(os.environ.get("RAG_TEST_ONLINE") == "1",
                         "needs a real dense embedding model for a meaningful confidence score; run with RAG_TEST_ONLINE=1")
    def test_16_coverage_abstention_on_irrelevant_query(self):
        pipeline = MedicalRAGCSVEPipeline(data_dir=DATA_DIR, use_llm=False)
        query = "How do I bake chocolate chip cookies at home with butter and sugar?"
        res = pipeline.run_query(query, top_k=3)
        self.assertTrue(res["is_abstained"])
        self.assertTrue(res["csve_result"]["coverage_abstention"])
        self.assertEqual(res["csve_result"]["verdict"], "ABSTAIN")
        self.assertIn("ABSTAIN", res["candidate_draft"])
        self.assertIn("MODE ABSTAIN", res["csve_result"]["mode"])

    def test_17_coverage_abstention_gate_is_hermetic_by_default(self):
        """Regression guard: under the default offline test fixture, an unanswerable query must NOT fall through to
        a real LLM call - the whole point of the coverage-abstention gate is to prevent exactly that risk."""
        res = self.pipeline.run_query("How do I bake chocolate chip cookies?",
                                      candidate_draft="placeholder (never generated for real)", top_k=3)
        self.assertFalse(res["is_abstained"])  # candidate_draft supplied -> gate does not apply
        self.assertEqual(res["draft_source"], "provided")

if __name__ == "__main__":
    unittest.main()
