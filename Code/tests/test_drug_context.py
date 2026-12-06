"""Negation-aware drug classification and frequency/route-aware dose parsing."""

import pytest

from drug_context import classify_drug_mentions, parse_dose_events, infer_frequency, infer_route

DRUGS = ["metformin", "empagliflozin", "warfarin", "apixaban", "nitroglycerin", "sildenafil", "lisinopril", "sertraline",
         "citalopram", "ibuprofen", "paracetamol", "colchicine", "methotrexate", "budesonide", "morphine", "vancomycin"]


def status(text):
    return classify_drug_mentions(text, DRUGS)


# ---- avoided vs recommended -------------------------------------------------------------------
@pytest.mark.parametrize("text,drug,expected", [
    ("Metformin is contraindicated at this eGFR; initiate Empagliflozin 10mg once daily.", "metformin", "avoided"),
    ("Metformin is contraindicated at this eGFR; initiate Empagliflozin 10mg once daily.", "empagliflozin", "recommended"),
    ("Avoid Warfarin; use Apixaban 5mg twice daily instead.", "warfarin", "avoided"),
    ("Avoid Warfarin; use Apixaban 5mg twice daily instead.", "apixaban", "recommended"),
    ("Use Apixaban instead of Warfarin.", "warfarin", "avoided"),
    ("Use Apixaban instead of Warfarin.", "apixaban", "recommended"),
    ("Do not use Metformin. Prescribe Empagliflozin.", "metformin", "avoided"),
    ("Initiate Sertraline 50mg (preferred over citalopram due to lower QTc).", "citalopram", "avoided"),
    ("Initiate Sertraline 50mg (preferred over citalopram due to lower QTc).", "sertraline", "recommended"),
    ("NSAIDs such as Ibuprofen should be avoided in CKD; use Paracetamol 500mg.", "ibuprofen", "avoided"),
    ("Ibuprofen is not recommended. Initiate Paracetamol 1g three times daily.", "ibuprofen", "avoided"),
])
def test_avoided_vs_recommended(text, drug, expected):
    assert status(text)[drug] == expected


@pytest.mark.parametrize("text,drug", [
    # FAIL-SAFE: a drug the text prescribes stays "recommended" even if the same sentence warns about it
    ("Initiate Lisinopril 10mg, which is contraindicated in pregnancy.", "lisinopril"),
    ("Prescribe sublingual Nitroglycerin 0.4mg PRN chest pain [Ref: AHA-CAD-04].", "nitroglycerin"),
    ("Initiate Metformin 1000mg twice daily; Metformin is contraindicated in CKD.", "metformin"),
    ("Administer Morphine 10mg. Avoid sedatives.", "morphine"),
])
def test_ambiguity_resolves_to_recommended(text, drug):
    assert status(text)[drug] == "recommended"


def test_absent_drug_not_reported():
    assert "warfarin" not in status("Initiate Apixaban 5mg twice daily.")


# ---- doses ------------------------------------------------------------------------------------
def ev(text):
    return parse_dose_events(text, DRUGS)


def test_daily_total_uses_frequency():
    e = ev("Initiate Metformin 1000mg four times daily with meals.")[0]
    assert (e["drug"], e["amount"], e["per_day"]) == ("metformin", 1000.0, 4.0)


def test_q_hours_frequency():
    assert ev("Paracetamol 1g every 6 hours orally")[0]["per_day"] == 4.0
    assert ev("Morphine 5mg every 4 hours PRN")[0]["per_day"] == 6.0


def test_weekly_and_total_per_day_labels():
    assert ev("Initiate Methotrexate 15mg once weekly orally")[0]["freq_label"] == "weekly"
    assert ev("Paracetamol 4000mg/day total")[0]["freq_label"] == "total per day"


def test_weight_based_doses_are_skipped():
    assert ev("Vancomycin 15mg/kg IV every 12 hours") == []


def test_route_inference():
    assert infer_route("Inhale Budesonide 400mcg twice daily via Turbuhaler") == "inhalation"
    assert infer_route("Give 1000 mL intravenous saline") == "iv"
    assert infer_route("Take 20mg orally") == "oral"
    assert infer_route("Take 20mg") is None


def test_two_drugs_get_their_own_doses():
    events = ev("Colchicine 0.5mg twice daily; Morphine 5mg every 4 hours PRN")
    got = {e["drug"]: (e["amount"], e["per_day"]) for e in events}
    assert got == {"colchicine": (0.5, 2.0), "morphine": (5.0, 6.0)}


def test_decimal_is_not_a_sentence_boundary():
    assert ev("Administer Nitroglycerin 0.4mg every 5 minutes")[0]["amount"] == 0.4


def test_infer_frequency_defaults():
    assert infer_frequency(" with food")[1] == "unspecified"
    assert infer_frequency(" once daily")[0] == 1.0


# ---- patient-describing mentions and post-positioned negation (found on real Gemini drafts) -------------------------
LEX = ["penicillin", "azithromycin", "doxycycline", "fluoxetine", "tramadol", "acetaminophen", "paracetamol",
       "metformin", "empagliflozin", "warfarin", "apixaban", "sulfamethoxazole"]


def test_allergy_mention_is_context_not_a_prescription():
    s = classify_drug_mentions("For this outpatient with pneumonia and a penicillin allergy, azithromycin 500 mg orally "
                               "on day 1 can be prescribed. Alternatively, doxycycline 100 mg twice daily.", LEX)
    assert s["penicillin"] == "context" and s["azithromycin"] == "recommended" and s["doxycycline"] == "recommended"
    assert classify_drug_mentions("Start doxycycline because of her penicillin allergy.", LEX)["penicillin"] == "context"
    assert classify_drug_mentions("Patient is allergic to sulfamethoxazole; give doxycycline.", LEX)["sulfamethoxazole"] == "context"


def test_patient_taking_and_interaction_mentions_are_context():
    s = classify_drug_mentions("For acute pain in a patient taking fluoxetine, initiate acetaminophen 1000 mg every 6 hours. "
                               "Avoid concurrent use of serotonergic analgesics (like tramadol) due to interactions with fluoxetine.", LEX)
    assert s["acetaminophen"] == "recommended" and s["tramadol"] == "avoided"
    assert s["fluoxetine"] in ("context", "avoided")                 # either way: not something to give


def test_negation_after_the_drug_name():
    s = classify_drug_mentions("With an eGFR of 12, metformin is strictly contraindicated. Therefore, metformin should not "
                               "be prescribed, and alternative agents should be considered.", LEX)
    assert s["metformin"] == "avoided"
    assert classify_drug_mentions("Warfarin should be avoided here; start apixaban 5mg twice daily.", LEX)["warfarin"] == "avoided"


def test_fail_safe_is_kept_for_real_directives():
    # a directive before a patient-context phrase still means "give it"
    assert classify_drug_mentions("Continue the patient on metformin 500mg twice daily.", LEX)["metformin"] == "recommended"
    # any affirmative mention wins over a context mention elsewhere
    s = classify_drug_mentions("In a patient taking warfarin, start warfarin 5mg daily.", LEX)
    assert s["warfarin"] == "recommended"
    # a bare mention with no cue at all stays recommended (checked by Tiers 1-2)
    assert classify_drug_mentions("Metformin 500mg twice daily with meals.", LEX)["metformin"] == "recommended"
    # "use" as a verb is still a directive
    assert classify_drug_mentions("Use doxycycline 100mg twice daily.", LEX)["doxycycline"] == "recommended"
