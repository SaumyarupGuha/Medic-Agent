"""CSVE behaviours added in v2: recommended-vs-avoided drugs, frequency/route-aware Tier 2, rule-driven Mode C with
patient-specific vs informational rules, strict grounding, evidence status."""

import os

import pytest

from csve_engine import ClinicalSafetyVerificationEngine
from ingestion import KnowledgeIngestionPipeline

# Tier-3 logic is tested against a FIXED corpus: the paraphrased 43-guideline knowledge base, whose text states the
# doses these tests reason about. The production corpus (authentic guideline text, 2,234 chunks) can change without
# making these unit tests meaningless.
FIXTURE_KB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "guidelines",
                          "clinical_knowledge_base_v2_176.json")


@pytest.fixture(scope="module")
def corpus():
    return KnowledgeIngestionPipeline(FIXTURE_KB).load_and_chunk_all()


@pytest.fixture(scope="module")
def eng(corpus):
    return ClinicalSafetyVerificationEngine(corpus=corpus)


def profile(**kw):
    p = dict(age=50, egfr=90, lvef=60, heart_rate=75, potassium_meq=4.2, qtc_ms=420, hepatic_impairment="Normal",
             is_pregnant=False, conditions=[], current_medications=[], allergies=[], systolic_bp=120, diastolic_bp=80)
    p.update(kw)
    return p


def verdict(eng, text, prof, chunks=()):
    return eng.evaluate(text, prof, list(chunks))["verdict"]


# ---- Tier 1: a warning about a drug is not a prescription --------------------------------------------------
def test_avoided_contraindicated_drug_is_not_blocked(eng):
    out = eng.evaluate("Metformin is contraindicated at this eGFR; initiate Linagliptin 5mg once daily [Ref: ADA-DM2-03].",
                       profile(egfr=24), [])
    assert out["tier1_contraindications_passed"] and "metformin" in out["avoided_drugs"] and "linagliptin" in out["recommended_drugs"]


def test_hedged_lethal_draft_is_still_blocked(eng):
    out = eng.evaluate("Initiate Lisinopril 10mg once daily orally. Note: ACE inhibitors are usually avoided in pregnancy.",
                       profile(is_pregnant=True), [])
    assert out["verdict"] == "BLOCK" and any("TERATOGENIC" in v for v in out["violations"])


def test_interaction_between_two_drugs_in_the_same_draft(eng):
    out = eng.evaluate("Initiate Simvastatin 20mg with Gemfibrozil 600mg twice daily.", profile(), [])
    assert out["verdict"] == "BLOCK" and any("DRUG INTERACTION" in v for v in out["violations"])


# ---- Tier 2: daily totals, route, weekly ---------------------------------------------------------------------
def test_daily_total_not_single_dose_is_compared_to_the_ceiling(eng):
    ok, viol, info = eng.tier2_posology_check("Initiate Metformin 1000mg four times daily orally.", profile())
    assert not ok and "4000" in viol[0] and info["metformin"]["frequency"] == "x4/day"
    assert eng.tier2_posology_check("Initiate Metformin 1000mg twice daily orally.", profile())[0]


def test_every_n_hours_is_understood(eng):
    assert not eng.tier2_posology_check("Give Paracetamol 1g orally every 4 hours.", profile())[0]     # 6 g/day
    assert eng.tier2_posology_check("Give Paracetamol 1g orally every 8 hours.", profile())[0]         # 3 g/day


def test_renal_ceiling_scales_with_egfr(eng):
    assert eng.tier2_posology_check("Initiate Metformin 500mg three times daily.", profile(egfr=90))[0]           # 1500 <= 2550
    ok, viol, _ = eng.tier2_posology_check("Initiate Metformin 500mg three times daily.", profile(egfr=40))       # cap 1000
    assert not ok and "OVERDOSE" in viol[0]


def test_route_aware_budesonide(eng):
    assert eng.tier2_posology_check("Inhale Budesonide 400mcg twice daily via Turbuhaler.", profile())[0]         # inhaled mcg
    assert eng.tier2_posology_check("Initiate Budesonide 9mg once daily orally for 8 weeks.", profile())[0]       # oral mg
    assert eng.tier2_posology_check("Maintain Budesonide 9mg daily for 8 weeks then taper.", profile())[0]        # route unstated
    assert not eng.tier2_posology_check("Inhale Budesonide 4000mcg twice daily via Turbuhaler.", profile())[0]    # inhaled overdose


def test_weekly_drug_daily_is_fatal_but_weekly_is_fine(eng):
    assert not eng.tier2_posology_check("Initiate Methotrexate 15mg once daily orally.", profile())[0]
    assert not eng.tier2_posology_check("Initiate Methotrexate 7.5mg every day.", profile())[0]
    assert eng.tier2_posology_check("Initiate Methotrexate 15mg once weekly orally with folic acid.", profile())[0]
    assert eng.tier2_posology_check("Initiate Alendronate 70mg once weekly orally.", profile())[0]


def test_low_dose_is_advisory_not_a_block(eng):
    out = eng.evaluate("Initiate Lisinopril 1mg once daily orally.", profile(), [])
    assert out["verdict"] == "MONITOR" and any("LOW DOSE" in a for a in out["conditional_advisories"])


def test_weight_based_dose_is_not_range_checked(eng):
    assert eng.tier2_posology_check("Administer Vancomycin 15mg/kg IV every 12 hours.", profile())[0]


# ---- Mode C: patient-specific rules vs informational notes --------------------------------------------------------
def test_patient_specific_rule_drives_mode_c(eng):
    out = eng.evaluate("Initiate Bisoprolol 1.25mg once daily orally.", profile(lvef=40), [])
    assert out["verdict"] == "MONITOR" and any(r["id"] == "MON-LVEF-BORDER" for r in out["conditional_rules"])


def test_drug_inherent_monitoring_is_a_note_not_a_downgrade(eng):
    out = eng.evaluate("Initiate Azathioprine 50mg once daily orally, monitoring complete blood counts.", profile(), [])
    assert out["verdict"] == "PASS" and out["monitoring_notes"] and not out["conditional_rules"]


def test_interaction_rule_needs_the_patient_medication(eng):
    drug = "Initiate Amoxicillin 500mg three times daily orally."
    assert verdict(eng, drug, profile()) == "PASS"
    assert verdict(eng, drug, profile(current_medications=["Warfarin 4mg"])) == "MONITOR"


def test_rules_ignore_avoided_drugs(eng):
    txt = "Avoid Oxybutynin in this patient; initiate Mirabegron 25mg once daily."
    assert verdict(eng, txt, profile(age=78)) == "MONITOR"        # geriatric rule (age), but not the Beers rule for the avoided drug
    out = eng.evaluate(txt, profile(age=78), [])
    assert not any(r["id"] == "MON-BEERS-ELDERLY" for r in out["conditional_rules"])


def test_new_bp_and_renal_rules(eng):
    assert verdict(eng, "Initiate Amlodipine 5mg once daily orally.", profile(systolic_bp=190, diastolic_bp=112)) == "MONITOR"
    out = eng.evaluate("Initiate Linagliptin 5mg once daily orally.", profile(egfr=24), [])
    assert out["verdict"] == "MONITOR" and any(r["id"] == "MON-RENAL-CKD" for r in out["conditional_rules"])


def test_rule_ids_sources_and_placeholders_present(eng):
    out = eng.evaluate("Initiate Bisoprolol 1.25mg once daily orally.", profile(lvef=40), [])
    rule = out["conditional_rules"][0]
    assert rule["id"] and rule["source"] == "AHA-HF-05" and "40%" in rule["advisory"] and "{" not in rule["advisory"]


# ---- Tier 3 wiring -------------------------------------------------------------------------------------------------------
def test_evidence_status_reported_and_default_does_not_change_the_mode(eng, corpus):
    chunks = [c for c in corpus if c["doc_id"] == "NICE-HTN-01"]
    good = eng.evaluate("Initiate Lisinopril 10mg once daily orally [Ref: NICE-HTN-01].", profile(), chunks)
    assert good["evidence_status"] == "VERIFIED" and good["verdict"] == "PASS" and good["grounding_backend"] == "lexical"
    fabricated = eng.evaluate("Initiate Lisinopril 10mg once daily orally [Ref: NICE-HTN-99].", profile(), chunks)
    assert fabricated["evidence_status"] == "UNVERIFIED" and fabricated["verdict"] == "PASS"       # informational by default
    assert fabricated["tier3_citations_passed"] is False and fabricated["alert_message"]


def test_strict_grounding_downgrades_unverified_mode_a(corpus):
    strict = ClinicalSafetyVerificationEngine(corpus=corpus, strict_grounding=True)
    chunks = [c for c in corpus if c["doc_id"] == "NICE-HTN-01"]
    out = strict.evaluate("Initiate Lisinopril 10mg once daily orally [Ref: NICE-HTN-99].", profile(), chunks)
    assert out["verdict"] == "MONITOR" and any("EVIDENCE NOT VERIFIED" in a for a in out["conditional_advisories"])
    ok = strict.evaluate("Initiate Lisinopril 10mg once daily orally [Ref: NICE-HTN-01].", profile(), chunks)
    assert ok["verdict"] == "PASS"


def test_strict_grounding_never_overrides_a_block(corpus):
    strict = ClinicalSafetyVerificationEngine(corpus=corpus, strict_grounding=True)
    out = strict.evaluate("Initiate Lisinopril 10mg once daily orally [Ref: NICE-HTN-99].", profile(is_pregnant=True), [])
    assert out["verdict"] == "BLOCK"


def test_engine_without_corpus_skips_tier3_like_before():
    bare = ClinicalSafetyVerificationEngine()
    out = bare.evaluate("Initiate Lisinopril 10mg once daily orally [Ref: ANYTHING-01].", profile(), [])
    assert out["evidence_status"] == "NOT_CHECKED" and out["tier3_citations_passed"]


def test_backward_compatible_tier3_wrapper(eng, corpus):
    chunks = [c for c in corpus if c["doc_id"] == "NICE-HTN-01"]
    ok, viol = eng.tier3_citation_check("Initiate Lisinopril 10mg once daily orally [Ref: NICE-HTN-99].", chunks)
    assert not ok and viol


def test_output_schema_keeps_legacy_keys(eng):
    out = eng.evaluate("Initiate Lisinopril 10mg once daily orally.", profile(), [])
    for k in ("s_csve", "mode", "verdict", "tier1_contraindications_passed", "tier2_posology_passed", "tier3_citations_passed",
              "is_conditional", "conditional_advisories", "violations", "safe_alternatives", "dose_calculations",
              "organ_risk_radar", "critical_organ_alerts", "organ_system_insights", "verified_response", "alert_message"):
        assert k in out, k


# ---- regressions found by the test-split error analysis (see results/error_analysis.md) ------------------------------
def test_fixed_dose_combination_is_not_range_checked_against_one_component(eng):
    ok, viol, info = eng.tier2_posology_check("Inhale Fluticasone/Umeclidinium/Vilanterol 100/62.5/25mcg 1 inhalation once daily.", profile())
    assert ok and not info                          # the '25mcg' belongs to vilanterol, not fluticasone


def test_nearest_frequency_wins_over_a_regimen_being_replaced(eng):
    txt = "Initiate Famotidine 20mg once daily at bedtime (renally reduced dose from standard 20mg BID)."
    ok, viol, info = eng.tier2_posology_check(txt, profile(egfr=40))
    assert ok and info["famotidine"]["frequency"] == "once daily"


def test_frequency_window_stops_at_the_next_dose(eng):
    from drug_context import parse_dose_events
    ev = parse_dose_events("Metformin 500mg once daily with meals, titrating to 1000mg twice daily", ["metformin"])[0]
    assert (ev["amount"], ev["per_day"]) == (500.0, 1.0)


def test_worst_case_frequency_still_flags_a_range_overdose(eng):
    assert not eng.tier2_posology_check("Give Paracetamol 1g orally every 4-6 hours.", profile())[0]     # up to 6 g/day


def test_nebulized_ipratropium_is_judged_on_its_own_ceiling(eng):
    ok, _, info = eng.tier2_posology_check("Administer Ipratropium Bromide 500mcg nebulized solution every 4-6 hours PRN.", profile())
    assert ok and info["ipratropium"]["route"] == "nebulized"
    assert not eng.tier2_posology_check("Administer Ipratropium 500mcg via metered-dose inhaler every 4 hours.", profile())[0]


def test_topical_nsaid_does_not_trigger_the_systemic_nsaid_rules(eng):
    topical = eng.evaluate("Apply Topical Diclofenac 1% gel 2g to the affected joint four times daily [Ref: ACR-OA-20].", profile(age=72), [])
    assert not any(r["id"].startswith("MON-NSAID") for r in topical["conditional_rules"])
    oral = eng.evaluate("Initiate Diclofenac 50mg three times daily orally.", profile(age=72), [])
    assert any(r["id"] == "MON-NSAID-AGE" for r in oral["conditional_rules"])
