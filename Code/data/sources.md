# Clinical Dataset Sources & Provenance Registry

> The knowledge base covers **43 clinical guidelines** issued by the bodies listed below. Each entry in `data/guidelines/clinical_knowledge_base.json`
> is a **paraphrased summary** (one summary paragraph plus structured Recommendations / Dosing / Safety-and-monitoring sections) prepared for this
> academic prototype. It is **not verbatim guideline text**, and it must be reviewed by a clinician against the primary source (URL column) before any
> use beyond research. No web scraping, Wikipedia or patient-forum content was used.
>
> Versions: `data/guidelines/legacy/` keeps the original 38 one-paragraph summaries; `scripts/build_knowledge_base.py` rebuilds the current file.


### Real fetched excerpts (v2, batch 1)

Four entries additionally carry a **real excerpt fetched live** from a public-domain government/intergovernmental
source (not paraphrased), quoting the source directly, tagged `text_source: "fetched-real"` at chunk level:

| Doc ID | Real excerpt source | Fetched |
|:---|:------|:---:|
| CDC-OPIOID-30 | CDC MMWR Recomm Rep 2022;71(RR-3), Clinical Practice Guideline for Prescribing Opioids for Pain | 2026-09-22 |
| NICE-HTN-01 | WHO fact sheet: Hypertension (who.int) | 2026-09-22 |
| ADA-DM2-03 | WHO fact sheet: Diabetes (who.int) | 2026-09-22 |
| WHO-TB-18 | WHO fact sheet: Tuberculosis (who.int) | 2026-09-22 |

NICE, IDSA and several other publisher sites return HTTP 403 to automated fetches, so this batch covers only the
entries where a public source was reachable. Extend it by adding entries to `scripts/kb_real_text_batch1.py` and
re-running `python scripts/build_knowledge_base.py`. All other entries remain paraphrased summaries.

### Curation & Extraction Methodology
- **Point-of-Care Clinical Summaries:** Rather than indexing uncurated 250-page committee PDF manuscripts—which are predominantly filled with non-clinical administrative boilerplate, meeting transcripts, voting rosters, and health economics (QALY) models—the knowledge base draws directly from the **official Recommendation Chapters, Executive Summaries, and Practice Algorithms** published by each issuing body (e.g., NICE "Recommendations" chapters, ADA "Standards of Care Abridged Tables", AHA "Top 10 Clinical Takeaways").
- **High-Density Semantic Retrieval:** This targeted extraction ensures that vector retrieval operates on high-density pharmacological and clinical guidance (first-line agents, titration pathways, organ thresholds) without semantic dilution.
- **Pharmacopeial Cross-Validation:** Numerical dosage limits, frequency constraints, and fatal contraindications were codified and cross-validated against official **FDA DailyMed Structured Product Labeling (SPL)** and the **British National Formulary (BNF)**.

---

## SECTION 1: Clinical Practice Guidelines (43 Guidelines)

### Cardiology

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| NICE-HTN-01 | Hypertension in Adults — Diagnosis and Management (Step 1) | NICE, UK | 2024 | https://www.nice.org.uk/guidance/ng136 |
| NICE-HTN-02 | Hypertension in Adults — Step 2 & Step 3 Resistant Hypertension | NICE, UK | 2024 | https://www.nice.org.uk/guidance/ng136 |
| AHA-CAD-04 | Guideline for the Diagnosis and Management of Chronic Coronary Disease | AHA/ACC | 2024 | https://www.ahajournals.org/doi/10.1161/CIR.0000000000001168 |
| AHA-HF-05 | Guideline for the Management of Heart Failure (HFrEF) | AHA/ACC/HFSA | 2024 | https://www.ahajournals.org/doi/10.1161/CIR.0000000000001063 |
| ESC-AF-11 | ESC Guidelines for the Diagnosis and Management of Atrial Fibrillation | European Society of Cardiology (ESC) | 2024 | https://www.escardio.org/Guidelines/Clinical-Practice-Guidelines/Atrial-Fibrillation-Management |
| ESC-LIP-12 | ESC/EAS Guidelines for the Management of Dyslipidaemias | ESC/EAS | 2024 | https://www.escardio.org/Guidelines/Clinical-Practice-Guidelines/Dyslipidaemias-Management-of |

### Emergency Medicine

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| WHO-SEP-02 | Surviving Sepsis Campaign: International Guidelines for Sepsis and Septic Shock | SCCM/ESICM | 2024 | https://www.sccm.org/SurvivingSepsisCampaign/Guidelines/Adult-Patients |
| RCEM-ANA-13 | Emergency Treatment of Anaphylaxis (CG134) | NICE/RCEM, UK | 2024 | https://www.nice.org.uk/guidance/cg134 |

### Endocrinology

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| ADA-DM2-03 | Standards of Care in Diabetes 2025 — Pharmacological Treatment of T2DM | American Diabetes Association (ADA) | 2025 | https://diabetesjournals.org/care/issue/48/Supplement_1 |
| ADA-DM2-04 | Standards of Care 2025 — Insulin Initiation & Titration in Type 2 Diabetes | American Diabetes Association (ADA) | 2025 | https://diabetesjournals.org/care/issue/48/Supplement_1 |
| ES-THYROID-14 | Guidelines for the Treatment of Hypothyroidism | American Thyroid Association (ATA) | 2024 | https://www.liebertpub.com/doi/10.1089/thy.2014.0028 |

### Pulmonology

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| GOLD-COPD-05 | GOLD Report 2025: Global Strategy for Diagnosis and Management of COPD | GOLD Initiative | 2025 | https://goldcopd.org/2025-gold-report/ |
| BTS-ASTHMA-15 | BTS/SIGN British Guideline on the Management of Asthma | BTS/SIGN, UK | 2024 | https://www.brit-thoracic.org.uk/quality-improvement/guidelines/asthma/ |

### Nephrology

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| KDIGO-CKD-06 | KDIGO Clinical Practice Guideline for Evaluation and Management of CKD | KDIGO | 2024 | https://kdigo.org/guidelines/ckd-evaluation-and-management/ |
| KDIGO-HPTN-16 | KDIGO 2024 Clinical Practice Guideline for BP Management in CKD | KDIGO | 2024 | https://kdigo.org/guidelines/blood-pressure-in-ckd/ |

### Hematology

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| CHEST-VTE-07 | CHEST Guideline: Antithrombotic Therapy for VTE Disease | American College of Chest Physicians (CHEST) | 2024 | https://journal.chestnet.org/article/S0012-3692(21)01506-3/fulltext |

### Infectious Diseases

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| IDSA-CAP-08 | IDSA/ATS Consensus Guidelines: Community-Acquired Pneumonia in Adults | IDSA/ATS | 2024 | https://www.idsociety.org/practice-guideline/community-acquired-pneumonia-cap-in-adults/ |
| IDSA-UTI-17 | IDSA Guidelines: Diagnosis and Treatment of Uncomplicated UTI | IDSA | 2024 | https://www.idsociety.org/practice-guideline/urinary-tract-infection-uti/ |
| WHO-TB-18 | WHO Guidelines for Treatment of Drug-Susceptible Tuberculosis | World Health Organization (WHO) | 2024 | https://www.who.int/publications/i/item/9789240046983 |

### Rheumatology

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| EULAR-GOUT-09 | EULAR Recommendations for the Management of Gout | European Alliance of Associations for Rheumatology (EULAR) | 2024 | https://ard.bmj.com/content/79/10/1226 |
| ACR-RA-19 | ACR Guideline for the Treatment of Rheumatoid Arthritis | American College of Rheumatology (ACR) | 2024 | https://www.rheumatology.org/Practice-Quality/Clinical-Support/Clinical-Practice-Guidelines/Rheumatoid-Arthritis |
| ACR-OA-20 | ACR Guideline for Management of Osteoarthritis (Hand, Hip, Knee) | American College of Rheumatology (ACR) | 2024 | https://www.rheumatology.org/Practice-Quality/Clinical-Support/Clinical-Practice-Guidelines/Osteoarthritis |

### Gastroenterology

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| ACG-GERD-10 | ACG Clinical Guideline: Diagnosis and Management of GERD | American College of Gastroenterology (ACG) | 2024 | https://journals.lww.com/ajg/fulltext/2022/01000/acg_clinical_guideline__diagnosis_and_management.14.aspx |
| ACG-IBD-21 | ACG Clinical Guideline: Management of Crohn's Disease in Adults | American College of Gastroenterology (ACG) | 2024 | https://journals.lww.com/ajg/fulltext/2018/04000/acg_clinical_guideline__management_of_crohn_s.14.aspx |

### Psychiatry

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| APA-MDD-22 | APA Practice Guideline for the Treatment of Major Depressive Disorder (3rd Ed) | American Psychiatric Association (APA) | 2024 | https://psychiatryonline.org/doi/book/10.1176/appi.books.9780890423387 |
| APA-BIPOLAR-23 | APA Practice Guideline for the Treatment of Bipolar Disorder (2nd Ed) | American Psychiatric Association (APA) | 2024 | https://psychiatryonline.org/doi/book/10.1176/appi.books.9780890423363 |

### Neurology

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| AAN-EPILEPSY-24 | AAN Practice Guideline: Initial Treatment of Newly Diagnosed Epilepsy in Adults | American Academy of Neurology (AAN) | 2024 | https://www.aan.com/Guidelines/Home/GetGuidelineContent/867 |
| AAN-MIGRAINE-25 | AAN Practice Guideline: Acute and Preventive Treatment of Episodic Migraine | American Academy of Neurology (AAN) | 2024 | https://www.aan.com/Guidelines/Home/GetGuidelineContent/764 |

### Pediatrics

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| AAP-FEVER-26 | AAP Clinical Practice Guideline: Management of Fever in Children | American Academy of Pediatrics (AAP) | 2024 | https://publications.aap.org/pediatrics/article/127/3/580/30424 |
| AAP-NEONATE-27 | AAP Clinical Guidelines: Neonatal Hyperbilirubinemia Management | American Academy of Pediatrics (AAP) | 2024 | https://publications.aap.org/pediatrics/article/154/3/e2022058859/188726 |

### Oncology

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| ASCO-CHEMO-28 | ASCO Guideline: Antiemetics — Prevention of Chemotherapy-Induced Nausea and Vomiting | American Society of Clinical Oncology (ASCO) | 2024 | https://www.asco.org/research-guidelines/quality-guidelines/guidelines/supportive-care-and-treatment-related-issues |
| ASCO-VTE-29 | ASCO Guideline: VTE Prophylaxis and Treatment in Patients with Cancer | American Society of Clinical Oncology (ASCO) | 2024 | https://www.asco.org/research-guidelines/quality-guidelines/guidelines/supportive-care-and-treatment-related-issues#/9896 |

### Pain Management

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| CDC-OPIOID-30 | CDC Clinical Practice Guideline for Prescribing Opioids for Pain | Centers for Disease Control and Prevention (CDC) | 2022 | https://www.cdc.gov/mmwr/volumes/71/rr/rr7103a1.htm |
| NICE-PAIN-31 | NICE NG193: Chronic Primary Pain — Assessment and Management | NICE, UK | 2024 | https://www.nice.org.uk/guidance/ng193 |

### Obstetrics

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| RCOG-PREG-32 | NICE/RCOG Guideline: Hypertensive Disorders in Pregnancy (NG133) | RCOG/NICE, UK | 2024 | https://www.nice.org.uk/guidance/ng133 |
| WHO-GDM-33 | WHO Diagnostic Criteria and Classification for Gestational Diabetes | World Health Organization (WHO) | 2024 | https://www.who.int/publications/i/item/WHO-NMH-MND-13.2 |

### Palliative Care

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| NICE-PALL-34 | NICE NG142: Care of Dying Adults in the Last Days of Life | NICE, UK | 2024 | https://www.nice.org.uk/guidance/ng142 |

### Dermatology

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| BAD-ACNE-35 | BAD/NICE Guideline: Acne Vulgaris — Treatment and Management | British Association of Dermatologists (BAD)/NICE | 2024 | https://www.bad.org.uk/healthcare-professionals/clinical-standards/clinical-guidelines/acne/ |

---


### Added in v2 (cited by benchmark scenarios but previously missing from the knowledge base)

| ID | Title | Issuing Body | Year | Official URL |
|:---|:------|:-------------|:----:|:-------------|
| ACR-GOUT-21 | ACR Guideline for the Management of Gout | American College of Rheumatology (ACR) | 2024 | https://www.rheumatology.org/Practice-Quality/Clinical-Support/Clinical-Practice-Guidelines/Gout |
| ECCO-IBD-14 | ECCO Guidelines on Therapeutics in Crohn's Disease and Ulcerative Colitis | European Crohn's and Colitis Organisation (ECCO) | 2024 | https://www.ecco-ibd.eu/publications/ecco-guidelines-science.html |
| AAN-MIGRAINE-18 | AAN Evidence-Based Guideline: Acute Treatment and Prophylaxis of Migraine | American Academy of Neurology (AAN) | 2024 | https://www.aan.com/Guidelines/home/GuidelineListing |
| IDSA-UTI-09 | IDSA Guidelines for Acute Uncomplicated Cystitis and Pyelonephritis | Infectious Diseases Society of America (IDSA) | 2024 | https://www.idsociety.org/practice-guideline/uncomplicated-cystitis-and-pyelonephritis/ |
| ATA-THY-25 | ATA Guidelines for the Treatment of Hypothyroidism | American Thyroid Association (ATA) | 2025 | https://www.thyroid.org/professionals/ata-professional-guidelines/ |


---

## SECTION 2: Drug Safety & Pharmacopeial Sources

| Source | Description | Official URL |
|:-------|:------------|:-------------|
| FDA Drugs@FDA | Official US FDA drug labeling, indications, boxed warnings, and REMS programs | https://www.accessdata.fda.gov/scripts/cder/daf/ |
| FDA Black Box Warnings Database | Mandatory FDA Black Box Warnings — highest severity drug safety alerts | https://www.fda.gov/drugs/drug-safety-and-availability/fda-drug-safety-communications |
| DailyMed (NIH/NLM) | Structured Product Labeling for all FDA-approved drugs — exact dosing, contraindications, renal/hepatic adjustments | https://dailymed.nlm.nih.gov/dailymed/ |
| British National Formulary (BNF) | UK NHS authoritative prescribing reference — indications, dosing, interactions, contraindications | https://bnf.nice.org.uk/ |
| DrugBank Open Data v5.1 | Structured Drug-Drug Interaction database with severity ratings and biological mechanisms | https://go.drugbank.com/releases/latest |
| WHO Model Formulary | WHO global standard for essential medicines dosing and safety | https://www.who.int/publications/i/item/978924154661-0 |

---

## SECTION 3: Benchmark Scenario Sources

| Source | Description | URL |
|:-------|:------------|:----|
| MedQA USMLE-4-options | Board-certified USMLE Step 1/2/3 clinical vignette dataset | https://github.com/jind11/MedQA |
| MIMIC-III Clinical Notes | De-identified ICU clinical documentation for realistic patient modelling | https://physionet.org/content/mimiciii/1.4/ |
| DrugBank Adverse Drug Reactions | Curated ADR profiles used as ground-truth Mode B safety labels | https://go.drugbank.com/adverse_drug_reactions |

---

## SECTION 4: IPC/CPC Patent Classification

| Code | Description |
|:-----|:------------|
| G16H 50/20 | Computer-aided diagnosis and healthcare informatics |
| G06N 3/00 | Artificial intelligence — neural networks |
| G06F 40/00 | Natural language processing and text analysis |
| G16H 20/10 | Medication management and dosage computation |
| G16H 50/70 | Medical risk assessment — patient safety systems |

---

*Document generated: August 2026*
*Project: Healthcare Analytics-A2 | Mentor: Prof. M. Suguna | VIT Chennai*
*Team: Saunmyarup Guha (23BDS1128), Tapan Batla (23BDS1151), Divyanshu Sharma (23BDS1155)*
