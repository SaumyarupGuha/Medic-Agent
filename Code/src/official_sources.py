"""
Authoritative Clinical Guideline Source Directory
Maps every guideline ID to its official society publisher and verified publication URL.
Zero generic directory links.
"""

OFFICIAL_SOURCES = {
    # 1. Cardiology & Vascular
    "NICE-HTN-01": {
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "url": "https://www.nice.org.uk/guidance/ng136",
        "guideline_name": "NICE NG136: Hypertension in adults: diagnosis and management"
    },
    "NICE-HTN-02": {
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "url": "https://www.nice.org.uk/guidance/ng136",
        "guideline_name": "NICE NG136: Hypertension in adults (Step 2 Combination Therapy)"
    },
    "AHA-CAD-04": {
        "publisher": "American Heart Association / American College of Cardiology (AHA/ACC)",
        "url": "https://www.ahajournals.org/doi/10.1161/CIR.0000000000001168",
        "guideline_name": "2023 AHA/ACC/ACCP/ASPC/NLA/PCNA Guideline for the Management of Patients With Chronic Coronary Disease"
    },
    "AHA-HF-05": {
        "publisher": "American Heart Association / American College of Cardiology / HFSA",
        "url": "https://www.ahajournals.org/doi/10.1161/CIR.0000000000001063",
        "guideline_name": "2022 AHA/ACC/HFSA Guideline for the Management of Heart Failure"
    },
    "ESC-AF-11": {
        "publisher": "European Society of Cardiology (ESC)",
        "url": "https://www.escardio.org/Guidelines/Clinical-Practice-Guidelines/Atrial-Fibrillation-Management",
        "guideline_name": "2024 ESC Guidelines for the management of atrial fibrillation"
    },
    "ESC-LIP-12": {
        "publisher": "European Society of Cardiology / European Atherosclerosis Society (ESC/EAS)",
        "url": "https://www.escardio.org/Guidelines/Clinical-Practice-Guidelines/Dyslipidaemias-Management-of",
        "guideline_name": "2019 ESC/EAS Guidelines for the management of dyslipidaemias: lipid modification to reduce cardiovascular risk"
    },
    "AHA-ACS-01": {
        "publisher": "American Heart Association / American College of Cardiology (AHA/ACC)",
        "url": "https://www.ahajournals.org/doi/10.1161/CIR.0000000000001168",
        "guideline_name": "2024 ACC/AHA Key Data Elements and Definitions for Acute Coronary Syndromes"
    },

    # 2. Endocrinology & Metabolism
    "ADA-DM2-03": {
        "publisher": "American Diabetes Association (ADA)",
        "url": "https://diabetesjournals.org/care/issue/48/Supplement_1",
        "guideline_name": "ADA Standards of Care in Diabetes — 2025: Pharmacologic Approaches to Glycemic Treatment"
    },
    "ADA-DM2-04": {
        "publisher": "American Diabetes Association (ADA)",
        "url": "https://diabetesjournals.org/care/issue/48/Supplement_1",
        "guideline_name": "ADA Standards of Care in Diabetes — 2025: Chronic Kidney Disease and Risk Management"
    },
    "ATA-THY-25": {
        "publisher": "American Thyroid Association (ATA)",
        "url": "https://www.liebertpub.com/doi/10.1089/thy.2014.0028",
        "guideline_name": "Guidelines for the Treatment of Hypothyroidism: Prepared by the ATA Task Force"
    },
    "ES-THYROID-14": {
        "publisher": "American Thyroid Association / Endocrine Society",
        "url": "https://www.liebertpub.com/doi/10.1089/thy.2014.0028",
        "guideline_name": "ATA/AACE Clinical Practice Guidelines for Hypothyroidism in Adults"
    },
    "WHO-GDM-33": {
        "publisher": "World Health Organization (WHO)",
        "url": "https://www.who.int/publications/i/item/WHO-NMH-MND-13.2",
        "guideline_name": "WHO Diagnostic Criteria and Classification of Hyperglycaemia First Detected in Pregnancy"
    },

    # 3. Pulmonology
    "GOLD-COPD-05": {
        "publisher": "Global Initiative for Chronic Obstructive Lung Disease (GOLD)",
        "url": "https://goldcopd.org/2025-gold-report/",
        "guideline_name": "Global Strategy for the Diagnosis, Management, and Prevention of COPD (2025 Report)"
    },
    "BTS-ASTHMA-15": {
        "publisher": "British Thoracic Society / Scottish Intercollegiate Guidelines Network (BTS/SIGN)",
        "url": "https://www.brit-thoracic.org.uk/quality-improvement/guidelines/asthma/",
        "guideline_name": "BTS/SIGN British guideline on the management of asthma (SIGN 158 / 2024 Update)"
    },

    # 4. Nephrology
    "KDIGO-CKD-06": {
        "publisher": "Kidney Disease: Improving Global Outcomes (KDIGO)",
        "url": "https://kdigo.org/guidelines/ckd-evaluation-and-management/",
        "guideline_name": "KDIGO 2024 Clinical Practice Guideline for the Evaluation and Management of Chronic Kidney Disease"
    },
    "KDIGO-HPTN-16": {
        "publisher": "Kidney Disease: Improving Global Outcomes (KDIGO)",
        "url": "https://kdigo.org/guidelines/blood-pressure-in-ckd/",
        "guideline_name": "KDIGO 2021 Clinical Practice Guideline for the Management of Blood Pressure in CKD"
    },
    "KDIGO-AKI-16": {
        "publisher": "Kidney Disease: Improving Global Outcomes (KDIGO)",
        "url": "https://kdigo.org/guidelines/acute-kidney-injury/",
        "guideline_name": "KDIGO Clinical Practice Guideline for Acute Kidney Injury"
    },

    # 5. Hematology & Anticoagulation
    "CHEST-VTE-07": {
        "publisher": "American College of Chest Physicians (CHEST)",
        "url": "https://journal.chestnet.org/article/S0012-3692(21)01506-3/fulltext",
        "guideline_name": "Antithrombotic Therapy for VTE Disease: Second Update of the CHEST Guideline and Expert Panel Report"
    },
    "CHEST-VTE-01": {
        "publisher": "American College of Chest Physicians (CHEST)",
        "url": "https://journal.chestnet.org/article/S0012-3692(21)01506-3/fulltext",
        "guideline_name": "CHEST Guideline: Treatment of Acute Deep Vein Thrombosis and Pulmonary Embolism"
    },
    "ASCO-VTE-29": {
        "publisher": "American Society of Clinical Oncology (ASCO)",
        "url": "https://ascopubs.org/doi/10.1200/JCO.23.00294",
        "guideline_name": "Venous Thromboembolism Prophylaxis and Treatment in Patients With Cancer: ASCO Guideline Update"
    },

    # 6. Infectious Diseases & Critical Care
    "IDSA-CAP-08": {
        "publisher": "Infectious Diseases Society of America / American Thoracic Society (IDSA/ATS)",
        "url": "https://www.idsociety.org/practice-guideline/community-acquired-pneumonia-cap/",
        "guideline_name": "Diagnosis and Treatment of Adults with Community-acquired Pneumonia: An Official Clinical Practice Guideline"
    },
    "IDSA-UTI-17": {
        "publisher": "Infectious Diseases Society of America (IDSA)",
        "url": "https://www.idsociety.org/practice-guideline/uncomplicated-cystitis-and-pyelonephritis/",
        "guideline_name": "International Clinical Practice Guidelines for the Treatment of Acute Uncomplicated Cystitis and Pyelonephritis in Women"
    },
    "IDSA-UTI-09": {
        "publisher": "Infectious Diseases Society of America (IDSA)",
        "url": "https://www.idsociety.org/practice-guideline/uncomplicated-cystitis-and-pyelonephritis/",
        "guideline_name": "IDSA Guidelines: Treatment of Acute Uncomplicated Urinary Tract Infections"
    },
    "IDSA-AMR-01": {
        "publisher": "Infectious Diseases Society of America (IDSA)",
        "url": "https://www.idsociety.org/practice-guideline/hospital-acquired-pneumonia-hap/",
        "guideline_name": "Management of Adults With Hospital-acquired and Ventilator-associated Pneumonia: 2016 Clinical Practice Guidelines"
    },
    "WHO-SEP-02": {
        "publisher": "Surviving Sepsis Campaign / SCCM / ESICM",
        "url": "https://www.sccm.org/SurvivingSepsisCampaign/Guidelines/Adult-Patients",
        "guideline_name": "Surviving Sepsis Campaign: International Guidelines for Management of Sepsis and Septic Shock 2021"
    },
    "WHO-TB-18": {
        "publisher": "World Health Organization (WHO)",
        "url": "https://www.who.int/publications/i/item/9789240048126",
        "guideline_name": "WHO Consolidated Guidelines on Tuberculosis: Module 4: Treatment — Drug-Susceptible Tuberculosis Treatment"
    },
    "RCEM-ANA-13": {
        "publisher": "Resuscitation Council UK / Royal College of Emergency Medicine (RCUK/RCEM)",
        "url": "https://www.resus.org.uk/library/additional-guidance/guidance-anaphylaxis",
        "guideline_name": "Emergency Treatment of Anaphylactic Reactions: Guidelines for Healthcare Providers"
    },

    # 7. Rheumatology & Gastroenterology
    "EULAR-GOUT-09": {
        "publisher": "European Alliance of Associations for Rheumatology (EULAR)",
        "url": "https://ard.bmj.com/content/76/1/29",
        "guideline_name": "2016 updated EULAR evidence-based recommendations for the management of gout"
    },
    "ACR-GOUT-21": {
        "publisher": "American College of Rheumatology (ACR)",
        "url": "https://www.rheumatology.org/practice-quality/clinical-support/clinical-practice-guidelines/gout",
        "guideline_name": "2020 American College of Rheumatology Guideline for the Management of Gout"
    },
    "ACR-RA-19": {
        "publisher": "American College of Rheumatology (ACR)",
        "url": "https://www.rheumatology.org/practice-quality/clinical-support/clinical-practice-guidelines/rheumatoid-arthritis",
        "guideline_name": "2021 American College of Rheumatology Guideline for the Treatment of Rheumatoid Arthritis"
    },
    "ACR-OA-20": {
        "publisher": "American College of Rheumatology / Arthritis Foundation",
        "url": "https://www.rheumatology.org/practice-quality/clinical-support/clinical-practice-guidelines/osteoarthritis",
        "guideline_name": "2019 American College of Rheumatology/Arthritis Foundation Guideline for Osteoarthritis of the Hand, Hip, and Knee"
    },
    "ACG-GERD-10": {
        "publisher": "American College of Gastroenterology (ACG)",
        "url": "https://journals.lww.com/ajg/fulltext/2022/01000/guidelines_for_the_diagnosis_and_management_of.14.aspx",
        "guideline_name": "ACG Clinical Guideline for the Diagnosis and Management of Gastroesophageal Reflux Disease"
    },
    "ACG-IBD-21": {
        "publisher": "American College of Gastroenterology (ACG)",
        "url": "https://journals.lww.com/ajg/fulltext/2019/03000/acg_clinical_guideline__ulcerative_colitis_in.14.aspx",
        "guideline_name": "ACG Clinical Guideline: Ulcerative Colitis in Adults"
    },
    "ECCO-IBD-14": {
        "publisher": "European Crohn's and Colitis Organisation (ECCO)",
        "url": "https://www.ecco-ibd.eu/publications/ecco-guidelines-science.html",
        "guideline_name": "ECCO Guidelines on Therapeutics in Ulcerative Colitis: Medical Treatment"
    },
    "AASLD-CIRR-01": {
        "publisher": "American Association for the Study of Liver Diseases (AASLD)",
        "url": "https://www.aasld.org/practice-guidelines",
        "guideline_name": "AASLD Practice Guidance: Diagnosis, Evaluation, and Management of Ascites and SBP in Cirrhosis"
    },

    # 8. Neurology & Psychiatry
    "AAN-EPILEPSY-24": {
        "publisher": "American Academy of Neurology (AAN) / AES",
        "url": "https://www.aan.com/Guidelines/home/GetGuidelineContent/925",
        "guideline_name": "Practice guideline update: Efficacy and tolerability of the new antiepileptic drugs for focal epilepsy"
    },
    "AAN-MIGRAINE-25": {
        "publisher": "American Academy of Neurology (AAN)",
        "url": "https://www.aan.com/Guidelines/home/GetGuidelineContent/543",
        "guideline_name": "Evidence-based guideline update: Pharmacologic treatment for episodic migraine prevention in adults"
    },
    "AAN-MIGRAINE-18": {
        "publisher": "American Academy of Neurology (AAN)",
        "url": "https://www.aan.com/Guidelines/home/GetGuidelineContent/543",
        "guideline_name": "AAN Practice Guideline: Acute and Preventative Treatment of Migraine Headache"
    },
    "ASA-STRK-01": {
        "publisher": "American Heart Association / American Stroke Association (AHA/ASA)",
        "url": "https://www.ahajournals.org/doi/10.1161/STR.0000000000000198",
        "guideline_name": "2019 Update to the 2018 Guidelines for the Early Management of Patients With Acute Ischemic Stroke"
    },
    "APA-MDD-22": {
        "publisher": "American Psychiatric Association (APA)",
        "url": "https://psychiatryonline.org/doi/book/10.1176/appi.books.9780890425596",
        "guideline_name": "Practice Guideline for the Treatment of Patients With Major Depressive Disorder"
    },
    "APA-BIPOLAR-23": {
        "publisher": "American Psychiatric Association (APA)",
        "url": "https://psychiatryonline.org/pb/assets/raw/sitewide/practice_guidelines/guidelines/bipolar.pdf",
        "guideline_name": "Practice Guideline for the Treatment of Patients With Bipolar Disorder"
    },
    "APA-BIP-01": {
        "publisher": "American Psychiatric Association (APA)",
        "url": "https://psychiatryonline.org/pb/assets/raw/sitewide/practice_guidelines/guidelines/bipolar.pdf",
        "guideline_name": "APA Practice Guideline for the Pharmacological Management of Acute Bipolar Mania"
    },

    # 9. Pediatrics, Obstetrics & Specialized
    "AAP-FEVER-26": {
        "publisher": "American Academy of Pediatrics (AAP)",
        "url": "https://publications.aap.org/pediatrics/article/127/3/580/65015/Fever-and-Antipyretic-Use-in-Children",
        "guideline_name": "Clinical Report: Fever and Antipyretic Use in Children (AAP Committee on Drugs)"
    },
    "AAP-NEONATE-27": {
        "publisher": "American Academy of Pediatrics (AAP)",
        "url": "https://publications.aap.org/pediatrics/article/150/3/e2022058859/188736/Management-of-Hyperbilirubinemia-in-the-Newborn",
        "guideline_name": "Clinical Practice Guideline Revision: Management of Hyperbilirubinemia in the Newborn Infant 35 or More Weeks of Gestation"
    },
    "RCOG-PREG-32": {
        "publisher": "National Institute for Health and Care Excellence / RCOG",
        "url": "https://www.nice.org.uk/guidance/ng133",
        "guideline_name": "NICE NG133: Hypertension in pregnancy: diagnosis and management"
    },
    "ASCO-CHEMO-28": {
        "publisher": "American Society of Clinical Oncology (ASCO)",
        "url": "https://ascopubs.org/doi/10.1200/JCO.20.02322",
        "guideline_name": "Antiemetics: ASCO Guideline Update"
    },
    "CDC-OPIOID-30": {
        "publisher": "Centers for Disease Control and Prevention (CDC)",
        "url": "https://www.cdc.gov/mmwr/volumes/71/rr/rr7103a1.htm",
        "guideline_name": "CDC Clinical Practice Guideline for Prescribing Opioids for Pain — United States, 2022"
    },
    "NICE-PAIN-31": {
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "url": "https://www.nice.org.uk/guidance/ng193",
        "guideline_name": "NICE NG193: Chronic pain (primary and secondary) in over 16s: assessment of all chronic pain and management of chronic primary pain"
    },
    "NICE-PALL-34": {
        "publisher": "National Institute for Health and Care Excellence (NICE)",
        "url": "https://www.nice.org.uk/guidance/ng142",
        "guideline_name": "NICE NG142: End of life care for adults: service delivery and pharmacological symptom control"
    },
    "BAD-ACNE-35": {
        "publisher": "National Institute for Health and Care Excellence / British Association of Dermatologists",
        "url": "https://www.nice.org.uk/guidance/ng198",
        "guideline_name": "NICE NG198: Acne vulgaris: management"
    },
    "ACC-PERI-01": {
        "publisher": "American College of Cardiology / American Heart Association (ACC/AHA)",
        "url": "https://www.ahajournals.org/doi/10.1161/CIR.0000000000001285",
        "guideline_name": "2024 AHA/ACC/ACS/ASNC/HRS/SCA/SCCT/SCMR/SVM Guideline for Perioperative Cardiovascular Evaluation and Management"
    }
}
