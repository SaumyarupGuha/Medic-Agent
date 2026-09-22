"""Clinical note parser: extraction, negation, plausibility bounds, renal inference."""

import pytest

from note_parser import parse_clinical_note as P, ckd_epi_2021, is_negated


def test_full_note_roundtrip():
    p = P("62yo male, BP 148/92, HR 88, eGFR 42, LVEF 35%, K+ 4.8, allergic to Penicillin, taking Sildenafil 50mg, CAD, acute angina")
    assert (p["age"], p["gender"]) == (62, "Male")
    assert (p["systolic_bp"], p["diastolic_bp"], p["heart_rate"]) == (148, 92, 88)
    assert (p["egfr"], p["lvef"], p["potassium_meq"]) == (42, 35, 4.8)
    assert p["allergies"] == ["Penicillin"]                       # the allergy list ends at the comma-clause
    assert any("sildenafil" in m.lower() for m in p["current_medications"])
    assert p["egfr_reported"] and p["bp_reported"] and p["age_reported"]


def test_defaults_are_flagged_not_reported():
    p = P("cough for two days")
    assert not p["age_reported"] and not p["egfr_reported"] and not p["bp_reported"]
    assert p["egfr"] == 90 and p["egfr_source"] == "default"


# ---- safety-relevant behaviours ---------------------------------------------------------------
def test_egfr_less_than_is_below_the_bound():
    """'eGFR <30' must fire every 'eGFR < 30' contraindication, so it cannot be stored as 30."""
    p = P("58M, eGFR <30, on lisinopril")
    assert p["egfr"] == 29 and p["egfr"] < 30
    assert any("eGFR" in n for n in p["parse_notes"])


def test_not_pregnant_is_not_pregnant():
    assert P("She is not pregnant. 29 year old female with UTI symptoms.")["is_pregnant"] is False
    assert P("29F, pregnancy test negative, dysuria")["is_pregnant"] is False
    assert P("28 weeks pregnant, BP 150/95")["is_pregnant"] is True
    assert "Pregnancy (28 Weeks Gestation)" in P("28 weeks pregnant, BP 150/95")["conditions"]


def test_35F_is_age_and_sex_not_a_temperature():
    p = P("35F with chest pain, BP 130/85")
    assert (p["age"], p["gender"]) == (35, "Female")
    assert p["temperature_f"] is None


def test_temperature_needs_plausible_value():
    assert P("Temp 39.2 C, 8 year old girl")["temperature_f"] == pytest.approx(102.6, abs=0.1)
    assert P("temperature 101.5 F")["temperature_f"] == 101.5


def test_date_is_not_a_blood_pressure():
    p = P("Seen on 12/05. 45yo male, BP 128/82")
    assert (p["systolic_bp"], p["diastolic_bp"]) == (128, 82)
    p2 = P("Seen 12/05/2024. 45yo male, no BP recorded")
    assert not p2["bp_reported"]


def test_years_of_disease_is_not_age():
    assert P("diabetic for 5 years, 40yo M")["age"] == 40


# ---- negation ---------------------------------------------------------------------------------
def test_negated_conditions_not_recorded():
    p = P("Patient denies chest pain. 60 year old male, no history of asthma.")
    assert "Bronchial Asthma" not in p["conditions"]
    assert "Acute Angina / Chest Pain" not in p["conditions"]


def test_negation_does_not_leak_past_positive_words():
    p = P("no PMH, on lisinopril 10mg, has CKD stage 4, diabetic")
    assert any("CKD" in c for c in p["conditions"]) and "Type 2 Diabetes" in p["conditions"]


def test_negated_list_continues_across_commas():
    p = P("denies fever, cough and chest pain; 50yo male")
    assert not any("Chest Pain" in c for c in p["conditions"])


def test_is_negated_helper():
    text = "no history of asthma"
    assert is_negated(text, text.index("asthma"))
    text2 = "has asthma"
    assert not is_negated(text2, text2.index("asthma"))


def test_discontinued_and_denied_medications():
    p = P("45yo, stopped warfarin last month, not on metformin, takes lisinopril 10mg")
    meds = " ".join(p["current_medications"]).lower()
    assert "warfarin" not in meds and "metformin" not in meds and "lisinopril" in meds


# ---- allergies --------------------------------------------------------------------------------
def test_allergy_lists():
    assert P("40yo M, allergic to penicillin, sulfa and latex; on metformin 500mg")["allergies"] == ["Penicillin", "Sulfa", "Latex"]
    assert P("Allergies: peanuts, shellfish. 30F asthma")["allergies"] == ["Peanuts", "Shellfish"]
    assert P("50M, gluten allergy, has no known drug allergies")["allergies"] == []


def test_allergen_is_not_listed_as_a_medication():
    p = P("allergic to penicillin, needs an antibiotic")
    assert "Penicillin" in p["allergies"] and not any("penicillin" in m.lower() for m in p["current_medications"])


# ---- renal inference ---------------------------------------------------------------------------
def test_creatinine_to_egfr():
    p = P("72yo woman, creatinine 2.4 mg/dL")
    assert p["egfr_source"].startswith("estimated") and 15 <= p["egfr"] <= 30


def test_ckd_epi_reference_values():
    # CKD-EPI 2021 published check: 50-year-old man, Scr 1.0 mg/dL -> ~92 mL/min/1.73m2
    assert abs(ckd_epi_2021(1.0, 50, female=False) - 92) <= 2
    # unknown sex takes the lower estimate
    assert ckd_epi_2021(1.0, 50, None) <= ckd_epi_2021(1.0, 50, False)


def test_ckd_stage_maps_to_egfr():
    p = P("50yo with CKD stage 4")
    assert p["egfr"] == 22 and "inferred" in p["egfr_source"]


def test_hepatitis_is_not_cirrhosis():
    assert P("72yo, hepatitis B carrier")["hepatic_impairment"] == "Mild"
    assert P("60yo with decompensated cirrhosis")["hepatic_impairment"] == "Severe"
    assert P("no liver disease, 50yo")["hepatic_impairment"] == "None"


def test_word_boundaries():
    assert P("chief complaint headache, beef allergy")["lvef_reported"] is False
