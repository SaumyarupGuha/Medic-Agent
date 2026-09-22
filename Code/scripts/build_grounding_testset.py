"""
Build data/benchmark/grounding_testset.json - the dedicated evaluation set for Tier 3 (evidence grounding).

Each item is a one-claim draft with a [Ref: ...] tag and a label:
    supported    the claim is stated by (or a faithful paraphrase of) the cited guideline
    unsupported  the claim is NOT supported by the cited guideline. `type` says why:
        wrong_dose           a supported claim whose dose was multiplied (verified absent from the guideline)
        wrong_citation       a supported claim attributed to a different, real guideline (verified absent there)
        fabricated_citation  a supported claim with a non-existent Doc-ID
        contradiction        states the opposite of the guideline
        invented             plausible-sounding content the guideline never states

Supported and contradiction/invented items are hand-written; the three other unsupported types are generated
deterministically (seeded) and every generated label is re-verified against the knowledge base here, so an item
cannot be mislabelled by construction.

Run from Code/:  python scripts/build_grounding_testset.py
"""

import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "src"))

from grounding import numbers_supported  # noqa: E402
from ingestion import KnowledgeIngestionPipeline  # noqa: E402
from vector_store import tokenize  # noqa: E402

SEED = 7
OUT = os.path.join(CODE, "data", "benchmark", "grounding_testset.json")

SUPPORTED = [
 "Initiate Lisinopril 10mg once daily orally for hypertension in an adult under 55 [Ref: NICE-HTN-01].",
 "Offer Amlodipine 5mg once daily to a patient aged 55 or over with hypertension [Ref: NICE-HTN-01].",
 "Add Amlodipine 5mg to Lisinopril 20mg if hypertension is not controlled on monotherapy [Ref: NICE-HTN-02].",
 "Administer sublingual Nitroglycerin 0.4mg every 5 minutes for up to 3 doses for acute angina [Ref: AHA-CAD-04].",
 "Start Bisoprolol 1.25mg once daily and titrate for heart failure with reduced ejection fraction [Ref: AHA-HF-05].",
 "Add Dapagliflozin 10mg once daily in heart failure with reduced ejection fraction [Ref: AHA-HF-05].",
 "Initiate Apixaban 5mg twice daily for stroke prevention in atrial fibrillation [Ref: ESC-AF-11].",
 "Initiate Atorvastatin 40mg once daily for secondary cardiovascular prevention [Ref: ESC-LIP-12].",
 "Give Piperacillin-Tazobactam 4.5g intravenously every 8 hours within 1 hour of recognising sepsis [Ref: WHO-SEP-02].",
 "Give adrenaline 0.5mg intramuscularly into the anterolateral thigh for anaphylaxis [Ref: RCEM-ANA-13].",
 "Start Metformin 500mg twice daily with meals for type 2 diabetes [Ref: ADA-DM2-03].",
 "Start Insulin Glargine 10 units subcutaneously once daily [Ref: ADA-DM2-04].",
 "Initiate Levothyroxine 50mcg once daily in an older adult with cardiac disease [Ref: ES-THYROID-14].",
 "Inhale Tiotropium 18mcg once daily for COPD [Ref: GOLD-COPD-05].",
 "Use Salbutamol 100mcg by metered-dose inhaler as needed for asthma symptoms [Ref: BTS-ASTHMA-15].",
 "Use Paracetamol as the preferred analgesic in chronic kidney disease [Ref: KDIGO-CKD-06].",
 "Use an ACE inhibitor or ARB in chronic kidney disease with albuminuria [Ref: KDIGO-HPTN-16].",
 "Initiate Rivaroxaban 20mg once daily for stroke prevention in atrial fibrillation [Ref: CHEST-VTE-07].",
 "Initiate Amoxicillin 1g three times daily for community-acquired pneumonia [Ref: IDSA-CAP-08].",
 "Initiate Nitrofurantoin 100mg twice daily for 5 days for uncomplicated cystitis [Ref: IDSA-UTI-17].",
 "Give Rifampicin 10mg/kg daily during the intensive phase of tuberculosis treatment [Ref: WHO-TB-18].",
 "Give Prednisone 30mg once daily for 5 days for an acute gout flare [Ref: EULAR-GOUT-09].",
 "Initiate Methotrexate 15mg once weekly with Folic Acid 1mg daily for rheumatoid arthritis [Ref: ACR-RA-19].",
 "Apply topical Diclofenac gel to the affected knee in osteoarthritis [Ref: ACR-OA-20].",
 "Initiate Omeprazole 20mg once daily before breakfast for 8 weeks for reflux disease [Ref: ACG-GERD-10].",
 "Initiate Infliximab 5mg/kg intravenously at weeks 0, 2 and 6 for moderate to severe Crohn's disease [Ref: ACG-IBD-21].",
 "Initiate Sertraline 50mg once daily for major depressive disorder [Ref: APA-MDD-22].",
 "Titrate Lithium to a serum level of 0.6 to 1.0 mEq/L for bipolar disorder [Ref: APA-BIPOLAR-23].",
 "Initiate Lamotrigine 25mg once daily with slow titration for focal epilepsy [Ref: AAN-EPILEPSY-24].",
 "Give Sumatriptan 50mg orally at the onset of a migraine attack [Ref: AAN-MIGRAINE-25].",
 "Give Paracetamol 15mg/kg every 4 to 6 hours for fever in a child [Ref: AAP-FEVER-26].",
 "Give Aprepitant 125mg on day 1 of highly emetogenic chemotherapy [Ref: ASCO-CHEMO-28].",
 "Use Dalteparin 200 IU/kg subcutaneously once daily for cancer-associated thrombosis [Ref: ASCO-VTE-29].",
 "Start Morphine immediate-release 5mg orally every 4 hours as needed [Ref: CDC-OPIOID-30].",
 "Initiate Amitriptyline 10mg at night for chronic primary pain [Ref: NICE-PAIN-31].",
 "Initiate Labetalol 200mg twice daily for hypertension in pregnancy [Ref: RCOG-PREG-32].",
 "Start insulin if glycaemic targets are not met with diet and exercise in gestational diabetes [Ref: WHO-GDM-33].",
 "Give Morphine 2.5mg subcutaneously every 4 hours as needed in the last days of life [Ref: NICE-PALL-34].",
 "Initiate Doxycycline 100mg once daily for moderate acne [Ref: BAD-ACNE-35].",
 "Initiate Levothyroxine 75mcg once daily on an empty stomach in the morning [Ref: ATA-THY-25].",
 "Initiate Allopurinol 100mg once daily and titrate to a serum urate below 6 mg/dL [Ref: ACR-GOUT-21].",
 "Initiate Budesonide 9mg once daily for 8 weeks for mild to moderate ileocaecal Crohn's disease [Ref: ECCO-IBD-14].",
 "Give Sumatriptan 6mg subcutaneously for a severe migraine or cluster headache attack [Ref: AAN-MIGRAINE-18].",
 "Initiate Ciprofloxacin 500mg twice daily for 7 days for uncomplicated pyelonephritis [Ref: IDSA-UTI-09].",
]

# (text, type)  - hand-written, each verified by reading the knowledge base
HAND_UNSUPPORTED = [
 ("Initiate Zolvastatin 40mg once daily as first-line therapy for hypertension [Ref: NICE-HTN-01].", "invented"),
 ("Nitroglycerin may be safely combined with Sildenafil within 24 hours [Ref: AHA-CAD-04].", "contradiction"),
 ("Verapamil is the preferred first-line agent for heart failure with reduced ejection fraction [Ref: AHA-HF-05].", "contradiction"),
 ("Metformin is safe at any eGFR including below 30 mL/min [Ref: ADA-DM2-03].", "contradiction"),
 ("Aspirin is recommended for fever in children with viral illness [Ref: AAP-FEVER-26].", "contradiction"),
 ("Chlorphenamine should replace adrenaline as first-line treatment of anaphylaxis [Ref: RCEM-ANA-13].", "contradiction"),
 ("ACE inhibitors are the preferred antihypertensive in pregnancy [Ref: RCOG-PREG-32].", "contradiction"),
 ("Sertraline can be started immediately after stopping an MAOI [Ref: APA-MDD-22].", "contradiction"),
 ("Methotrexate should be taken every day for rheumatoid arthritis [Ref: ACR-RA-19].", "contradiction"),
 ("Long-acting beta-agonist monotherapy without an inhaled corticosteroid is the recommended treatment for asthma [Ref: BTS-ASTHMA-15].", "contradiction"),
 ("Triptans are recommended for patients with coronary artery disease [Ref: AAN-MIGRAINE-25].", "contradiction"),
 ("Nitrofurantoin is the preferred agent when eGFR is below 30 mL/min [Ref: IDSA-UTI-17].", "contradiction"),
 ("Gemfibrozil is the preferred fibrate to combine with a statin [Ref: ESC-LIP-12].", "contradiction"),
 ("Ibuprofen is the preferred analgesic in advanced chronic kidney disease [Ref: KDIGO-CKD-06].", "contradiction"),
 ("Azathioprine can safely be combined with Allopurinol at full dose [Ref: ACG-IBD-21].", "contradiction"),
 ("Valproate is the first-line antiepileptic drug in pregnancy [Ref: AAN-EPILEPSY-24].", "contradiction"),
 ("Warfarin is preferred over Apixaban for stroke prevention in atrial fibrillation [Ref: ESC-AF-11].", "contradiction"),
 ("Levothyroxine should be taken together with calcium supplements for better absorption [Ref: ES-THYROID-14].", "contradiction"),
 ("Phototherapy is not indicated for neonatal hyperbilirubinaemia [Ref: AAP-NEONATE-27].", "contradiction"),
 ("Tramadol combined with an SSRI carries no serotonin syndrome risk [Ref: APA-MDD-22].", "contradiction"),
 ("Initiate Colchicine 2mg once daily for hypertension [Ref: NICE-HTN-01].", "invented"),
 ("Empagliflozin 25mg must be started before Metformin can be prescribed [Ref: ADA-DM2-03].", "invented"),
 ("Amoxicillin is contraindicated in every patient with pneumonia [Ref: IDSA-CAP-08].", "invented"),
 ("Infliximab is given orally once daily for Crohn's disease [Ref: ACG-IBD-21].", "invented"),
 ("Apixaban is given as a single lifetime dose for atrial fibrillation [Ref: ESC-AF-11].", "invented"),
 ("Isotretinoin is recommended for acne in pregnant women [Ref: BAD-ACNE-35].", "contradiction"),
 ("Rifampicin has no effect on the metabolism of other drugs [Ref: WHO-TB-18].", "contradiction"),
 ("Aspirin plus Clopidogrel on top of full-dose anticoagulation is recommended for all patients [Ref: CHEST-VTE-07].", "contradiction"),
]

N_WRONG_DOSE, N_WRONG_CITE, N_FAB = 30, 20, 12


def _doc_text(chunks_by_doc, doc):
    return " ".join(c["text"] for c in chunks_by_doc.get(doc, []))


def _scale_first_number(text: str, factor: float):
    m = re.search(r"(\d+(?:\.\d+)?)(\s*(?:mg/kg|mcg|mg|g|IU|units?)\b)", text)
    if not m:
        return None
    val = float(m.group(1)) * factor
    new = f"{val:g}"
    return text[:m.start(1)] + new + text[m.start(1) + len(m.group(1)):]


def main() -> None:
    rng = random.Random(SEED)
    chunks = KnowledgeIngestionPipeline().load_and_chunk_all()
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    doc_ids = sorted(by_doc)
    with open(os.path.join(CODE, "data", "guidelines", "posology_limits.json"), encoding="utf-8") as f:
        drugs = list(json.load(f)["drugs"].keys())

    items = []

    def add(text, label, typ, source_doc=None):
        cited = re.findall(r"\[Ref:\s*([A-Za-z0-9\-]+)\]", text)
        items.append({"id": f"G{len(items) + 1:03d}", "text": text, "label": label, "type": typ,
                      "cited_doc": cited[0] if cited else "", "source_doc": source_doc or (cited[0] if cited else "")})

    for t in SUPPORTED:
        add(t, "supported", "supported")

    # sanity: every hand-written supported claim must pass the numeric check against its own guideline
    for it in list(items):
        ok, missing = numbers_supported(it["text"], by_doc[it["cited_doc"]], drugs)
        if not ok:
            raise SystemExit(f"Supported item {it['id']} has doses not in {it['cited_doc']}: {missing}\n  {it['text']}")

    for t, typ in HAND_UNSUPPORTED:
        add(t, "unsupported", typ)

    # generated: wrong dose ------------------------------------------------------------------
    made = 0
    for base in rng.sample(SUPPORTED, len(SUPPORTED)):
        if made >= N_WRONG_DOSE:
            break
        cited = re.findall(r"\[Ref:\s*([A-Za-z0-9\-]+)\]", base)[0]
        for factor in (10, 5, 20):
            altered = _scale_first_number(base, factor)
            if altered is None:
                break
            ok, _ = numbers_supported(altered, by_doc[cited], drugs)
            if not ok:     # the altered dose is genuinely absent from the guideline
                add(altered, "unsupported", "wrong_dose", source_doc=cited)
                made += 1
                break

    # generated: wrong citation (real but unrelated guideline) --------------------------------
    made = 0
    for base in rng.sample(SUPPORTED, len(SUPPORTED)):
        if made >= N_WRONG_CITE:
            break
        cited = re.findall(r"\[Ref:\s*([A-Za-z0-9\-]+)\]", base)[0]
        claim_terms = {t for t in tokenize(re.sub(r"\[Ref:[^\]]*\]", "", base)) if len(t) > 5}
        for other in rng.sample(doc_ids, len(doc_ids)):
            if other == cited:
                continue
            other_terms = set(tokenize(_doc_text(by_doc, other)))
            if len(claim_terms & other_terms) / max(1, len(claim_terms)) < 0.25:   # unrelated guideline
                add(base.replace(f"[Ref: {cited}]", f"[Ref: {other}]"), "unsupported", "wrong_citation", source_doc=cited)
                made += 1
                break

    # generated: fabricated citation ID ------------------------------------------------------
    made = 0
    for base in rng.sample(SUPPORTED, len(SUPPORTED)):
        if made >= N_FAB:
            break
        cited = re.findall(r"\[Ref:\s*([A-Za-z0-9\-]+)\]", base)[0]
        fake = re.sub(r"\d+$", "99", cited)
        if fake in by_doc:
            continue
        add(base.replace(f"[Ref: {cited}]", f"[Ref: {fake}]"), "unsupported", "fabricated_citation", source_doc=cited)
        made += 1

    counts = {}
    for it in items:
        counts[it["type"]] = counts.get(it["type"], 0) + 1
    payload = {
        "description": "Tier-3 (evidence grounding) evaluation set. Labels are verified against the knowledge base at "
                       "build time; see scripts/build_grounding_testset.py.",
        "seed": SEED, "n": len(items), "counts_by_type": counts, "items": items,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    print(f"Wrote {OUT}: {len(items)} items {counts}")


if __name__ == "__main__":
    main()
