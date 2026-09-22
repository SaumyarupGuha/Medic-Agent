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
