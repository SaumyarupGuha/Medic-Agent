"""
Real, fetched (not paraphrased-by-Claude) primary-source excerpts, merged into specific existing knowledge-base
entries by scripts/build_knowledge_base.py. Each entry was retrieved live from the cited public-domain government
/ intergovernmental source (CDC, WHO) on the date given, and the quoted phrases are the source's own wording
(quotation marks in the text below mark verbatim quotes as extracted). NICE and several other guideline sites
block automated fetches (HTTP 403), so this batch covers only the entries where a genuine public source was
reachable — it is a first, modest batch, not a full re-ingestion. Extend by adding entries here and re-running
``python scripts/build_knowledge_base.py``.

These excerpts are ADDED to (not a replacement for) the existing paraphrased 'sections' for the same doc_id, as a
clearly separate "Primary Source Excerpt (fetched)" section, so a reader can tell the two apart.
"""

FETCHED = {
    "CDC-OPIOID-30": {
        "source_name": "CDC Clinical Practice Guideline for Prescribing Opioids for Pain, 2022 (MMWR Recomm Rep 2022;71(No. RR-3))",
        "source_url": "https://www.cdc.gov/mmwr/volumes/71/rr/rr7103a1.htm",
        "fetch_date": "2026-09-22",
        "text": (
            "Verbatim excerpts fetched from the CDC MMWR guideline page. On dose thresholds: \"to discourage the "
            "misapplication of opioid pain medication dosage thresholds as inflexible standards, revised recommendation "
            "statement language emphasizes principles such as avoiding increasing dosage above levels likely to yield "
            "diminishing returns in benefits relative to risks to patients.\" More-specific dosage considerations are "
            "\"moved to implementation considerations that follow each recommendation statement, where more nuance is "
            "offered to inform clinical decision-making and individualized patient care.\" On benzodiazepine "
            "co-prescription: clinicians should \"use particular caution when prescribing benzodiazepines or other "
            "sedating medications with opioid pain medication\" and should \"review increased risks for respiratory "
            "depression when opioids are taken with benzodiazepines, other sedatives, alcohol, nonprescribed or illicit "
            "drugs (e.g., heroin), or other opioids.\" An example starting regimen given: \"hydrocodone 5 mg/acetaminophen "
            "325 mg, one tablet not more frequently than every 4 hours as needed.\""
        ),
    },
    "NICE-HTN-01": {
        "source_name": "WHO fact sheet: Hypertension (who.int)",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/hypertension",
        "fetch_date": "2026-09-22",
        "text": (
            "Verbatim excerpts fetched from the WHO hypertension fact sheet. Diagnosis: hypertension is confirmed when "
            "\"blood pressure readings on both days is >=140 mmHg\" systolic \"and/or the diastolic blood pressure "
            "readings on both days is >=90 mmHg\", measured on two separate occasions. WHO's 2021 guidance addresses "
            "\"the pharmacological treatment of hypertension in adults\", covering when to start treatment and "
            "follow-up intervals. Four drug classes are named: ACE inhibitors (enalapril, lisinopril) and angiotensin-2 "
            "receptor blockers (losartan, telmisartan), which \"relax blood vessels and prevent kidney damage\"; "
            "calcium channel blockers (amlodipine, felodipine), which \"relax blood vessels\"; and diuretics "
            "(hydrochlorothiazide, chlorthalidone), which eliminate \"extra water from the body, lowering blood "
            "pressure.\" Target: patients with cardiovascular disease, diabetes, chronic kidney disease or high "
            "cardiovascular risk should aim for \"less than 130/80\"; the goal for most other adults is \"less than "
            "140/90.\""
        ),
    },
    "ADA-DM2-03": {
        "source_name": "WHO fact sheet: Diabetes (who.int)",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/diabetes",
        "fetch_date": "2026-09-22",
        "text": (
            "Verbatim excerpts fetched from the WHO diabetes fact sheet. Blood-sugar-lowering medicines named: "
            "\"metformin\", \"sulfonylureas\", \"sodium-glucose co-transporters type 2 (SGLT-2) inhibitors\"; some "
            "patients also need \"insulin injections or other medicines.\" Alongside glucose-lowering therapy, "
            "\"people with diabetes often need medications to lower their blood pressure and statins to reduce the "
            "risk of complications.\" Lifestyle: \"one of the most important ways to treat diabetes is to keep a "
            "healthy lifestyle.\""
        ),
    },
    "WHO-TB-18": {
        "source_name": "WHO fact sheet: Tuberculosis (who.int)",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/tuberculosis",
        "fetch_date": "2026-09-22",
        "text": (
            "Verbatim excerpts fetched from the WHO tuberculosis fact sheet. Standard drug-susceptible TB treatment "
            "uses \"rifampicin\", \"isoniazid\", \"pyrazinamide\" and \"ethambutol\"; medications \"need to be taken "
            "daily for 4-6 months\" to be effective, and stopping early \"can prompt TB bacteria in the body to become "
            "resistant to the antibiotics.\""
        ),
    },
}
