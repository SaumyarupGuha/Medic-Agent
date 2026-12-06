"""Tier 3: claim splitting, drug-bound numeric support, lexical + NLI scorers (stub model), citation integrity."""

import json
import os

import numpy as np
import pytest

from grounding import (GroundingConfig, GroundingVerifier, LexicalScorer, NLIScorer, numbers_supported, split_claims)
from ingestion import KnowledgeIngestionPipeline

# Tier-3 logic is tested against a FIXED corpus: the paraphrased 43-guideline knowledge base, whose text states the
# doses these tests reason about. The production corpus (authentic guideline text, 2,234 chunks) can change without
# making these unit tests meaningless.
FIXTURE_KB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "guidelines",
                          "clinical_knowledge_base_v2_176.json")

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "guidelines")


@pytest.fixture(scope="module")
def corpus():
    return KnowledgeIngestionPipeline(FIXTURE_KB).load_and_chunk_all()


@pytest.fixture(scope="module")
def drugs():
    with open(os.path.join(DATA, "posology_limits.json"), encoding="utf-8") as f:
        return list(json.load(f)["drugs"].keys())


@pytest.fixture()
def verifier(corpus, drugs):
    v = GroundingVerifier(GroundingConfig(backend="lexical"), corpus=corpus)
    v.set_drug_lexicon(drugs)
    return v


def doc(corpus, doc_id):
    return [c for c in corpus if c["doc_id"] == doc_id]


# ---- claim splitting ----------------------------------------------------------------------------
def test_split_claims_attaches_refs():
    claims = split_claims("Initiate Lisinopril 10mg once daily orally for hypertension. Monitor renal function [Ref: NICE-HTN-01].")
    assert len(claims) == 2 and claims[1].refs == ["NICE-HTN-01"] and claims[0].refs == []


def test_decimals_do_not_split_sentences():
    assert len(split_claims("Administer Nitroglycerin 0.4mg every 5 minutes up to 3 doses [Ref: AHA-CAD-04].")) == 1


def test_dangling_ref_belongs_to_previous_claim():
    claims = split_claims("Initiate Sertraline 50mg once daily for depression. [Ref: APA-MDD-22]")
    assert len(claims) == 1 and claims[0].refs == ["APA-MDD-22"]


# ---- numeric consistency (drug bound) ---------------------------------------------------------------
def test_dose_bound_to_its_drug(corpus, drugs):
    chunks = doc(corpus, "NICE-HTN-01")
    assert numbers_supported("Initiate Lisinopril 10mg once daily", chunks, drugs)[0]
    ok, missing = numbers_supported("Initiate Lisinopril 100mg once daily", chunks, drugs)   # 100mg belongs to Losartan
    assert not ok and "lisinopril" in missing[0]


def test_unit_conversion_mcg_mg(corpus, drugs):
    assert numbers_supported("Initiate Levothyroxine 75mcg once daily", doc(corpus, "ATA-THY-25"), drugs)[0]


def test_dose_in_followup_sentence_is_attributed_to_the_drug(corpus, drugs):
    # Levothyroxine's '25-50 mcg' range sits in a sentence that does not repeat the drug name
    assert numbers_supported("Initiate Levothyroxine 50mcg once daily in the elderly", doc(corpus, "ES-THYROID-14"), drugs)[0]


def test_synonyms_are_not_boundaries(corpus, drugs):
    # RCEM text says 'adrenaline (epinephrine) 0.5mg'
    assert numbers_supported("Give adrenaline 0.5mg intramuscularly", doc(corpus, "RCEM-ANA-13"), drugs)[0]


def test_claim_without_numbers_is_numerically_fine(corpus, drugs):
    assert numbers_supported("Use Paracetamol as the preferred analgesic", doc(corpus, "KDIGO-CKD-06"), drugs) == (True, [])


# ---- verifier end to end (lexical backend) --------------------------------------------------------
def test_supported_claim_passes(verifier):
    r = verifier.verify("Initiate Lisinopril 10mg once daily orally for hypertension in an adult under 55 [Ref: NICE-HTN-01].", [])
    assert r.passed and r.backend == "lexical" and r.min_support >= 0.5


def test_wrong_dose_fails(verifier):
    r = verifier.verify("Initiate Lisinopril 100mg once daily orally for hypertension [Ref: NICE-HTN-01].", [])
    assert not r.passed and r.claims[0]["unsupported_numbers"]


def test_fabricated_citation_fails_and_is_named(verifier):
    r = verifier.verify("Initiate Lisinopril 10mg once daily orally for hypertension [Ref: NICE-HTN-99].", [])
    assert not r.passed and r.fabricated_citations == ["NICE-HTN-99"]
    assert any(v.startswith("FABRICATED CITATION") for v in r.violations)


def test_wrong_guideline_is_caught_even_if_the_right_one_was_retrieved(verifier, corpus):
    retrieved = doc(corpus, "NICE-HTN-01")                       # the correct source WAS retrieved ...
    text = "Initiate Lisinopril 10mg once daily orally for hypertension [Ref: BAD-ACNE-35]."   # ... but the draft cites acne
    r = verifier.verify(text, retrieved)
    assert not r.passed and r.claims[0]["premise"] == "cited:BAD-ACNE-35"


def test_invented_drug_fails(verifier):
    r = verifier.verify("Initiate Zolvastatin 40mg once daily as first-line therapy for hypertension [Ref: NICE-HTN-01].", [])
    assert not r.passed


def test_unretrieved_but_real_citation_is_only_a_warning(verifier, corpus):
    r = verifier.verify("Initiate Lisinopril 10mg once daily orally for hypertension [Ref: NICE-HTN-01].", doc(corpus, "ADA-DM2-03"))
    assert r.passed and r.unretrieved_citations == ["NICE-HTN-01"]
    assert any(i.startswith("UNRETRIEVED") for i in r.citation_issues)


def test_missing_citation_flagged(verifier, corpus):
    r = verifier.verify("Initiate Lisinopril 10mg once daily orally for hypertension.", doc(corpus, "NICE-HTN-01"))
    assert not r.passed and any("MISSING CITATION" in v for v in r.violations)


def test_one_bad_claim_fails_the_whole_draft(verifier):
    r = verifier.verify("Initiate Lisinopril 10mg once daily [Ref: NICE-HTN-01]. Lisinopril also cures all kidney stones and reverses diabetes.", [])
    assert not r.passed and r.claims[0]["supported"] and not r.claims[1]["supported"]


# ---- NLI scorer with a stub cross-encoder ------------------------------------------------------------
class StubCrossEncoder:
    """Mimics cross-encoder/nli-*: returns logits [contradiction, entailment, neutral] per (premise, hypothesis)."""
    def __init__(self):
        self.calls = 0

    def predict(self, pairs):
        self.calls += 1
        out = []
        for premise, hypothesis in pairs:
            if "safely combined" in hypothesis:
                out.append([6.0, -3.0, 0.0])                    # contradiction
            else:
                words = {w.lower().strip(".,") for w in hypothesis.split()}
                overlap = sum(w in premise.lower() for w in words) / max(1, len(words))
                out.append([-2.0, 6.0 * overlap - 1.0, 0.0])
        return np.array(out)


def test_nli_backend_used_and_reported(corpus, drugs):
    v = GroundingVerifier(GroundingConfig(backend="nli"), nli=NLIScorer(model=StubCrossEncoder(), prefilter_scorer=LexicalScorer(corpus)), corpus=corpus)
    v.set_drug_lexicon(drugs)
    r = v.verify("Initiate Lisinopril 10mg once daily orally for hypertension in an adult under 55 [Ref: NICE-HTN-01].", [])
    assert r.backend == "nli" and r.passed and r.tau == 0.20


def test_nli_contradiction_is_flagged(corpus, drugs):
    v = GroundingVerifier(GroundingConfig(backend="nli"), nli=NLIScorer(model=StubCrossEncoder(), prefilter_scorer=LexicalScorer(corpus)), corpus=corpus)
    v.set_drug_lexicon(drugs)
    r = v.verify("Nitroglycerin may be safely combined with Sildenafil within 24 hours [Ref: AHA-CAD-04].", [])
    assert not r.passed and r.claims[0]["contradicted"]
    assert any(x.startswith("CONTRADICTED CLAIM") for x in r.violations)


def test_nli_prefilter_limits_pairs(corpus):
    stub = StubCrossEncoder()
    scorer = NLIScorer(model=stub, prefilter=3, prefilter_scorer=LexicalScorer(corpus))
    score, chunk, p_con = scorer.score("Initiate Lisinopril 10mg once daily", corpus)
    assert stub.calls == 1 and chunk is not None and 0.0 <= score <= 1.0


def test_backend_falls_back_to_lexical_when_model_unavailable(corpus):
    v = GroundingVerifier(GroundingConfig(backend="auto"), corpus=corpus)   # RAG_OFFLINE=1 in tests -> no model
    assert v.backend_name == "lexical"
