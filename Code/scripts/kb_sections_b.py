"""
Section-level content for the expanded knowledge base (part B: rheumatology, GI, psychiatry, neurology,
paediatrics, oncology, pain, obstetrics, palliative, dermatology). See kb_sections_a.py for the caveat:
paraphrased summaries, clinician review required.
"""

SECTIONS_B = {
"EULAR-GOUT-09": [
 ("Recommendations", "Treat acute gout flares as early as possible with colchicine, an NSAID, or an oral glucocorticoid; an interleukin-1 blocker is reserved for patients in whom these are contraindicated. Start urate-lowering therapy in patients with recurrent flares, tophi, urate arthropathy or renal stones, with a treatment target of serum urate below 6 mg/dL (360 micromol/L)."),
 ("Dosing", "Colchicine 1mg followed by 0.5mg one hour later on day 1, then 0.5mg two to three times daily; Prednisone or Prednisolone 30 to 35mg once daily for 3 to 5 days. Allopurinol is started at 100mg once daily (50mg in CKD stage 3 or worse) and titrated upward every 2 to 4 weeks to reach the urate target. Prophylaxis against flares with low-dose Colchicine 0.5mg once daily is given for the first 6 months of urate-lowering therapy."),
 ("Safety and monitoring", "In eGFR below 30 mL/min avoid NSAIDs and high-dose Colchicine and prefer corticosteroids; in renal impairment do not repeat a Colchicine course within 14 days. Colchicine is dangerous with strong CYP3A4 or P-glycoprotein inhibitors such as Clarithromycin. Allopurinol must not be combined with Azathioprine because of severe myelosuppression. Check renal function and liver enzymes before and during urate-lowering therapy."),
],
"ACR-GOUT-21": [
 ("Recommendations", "For acute gout flares the ACR conditionally recommends low-dose Colchicine, NSAIDs, or oral glucocorticoids as first-line options, with topical or intra-articular options for limited joint involvement. Urate-lowering therapy with Allopurinol is the preferred first-line agent for patients with frequent flares, tophi or radiographic damage, titrated to a serum urate below 6 mg/dL, and anti-inflammatory prophylaxis is given for 3 to 6 months when it is started."),
 ("Dosing", "Low-dose Colchicine is 1.2mg (two 0.6mg tablets) followed by 0.6mg one hour later; where 0.5mg tablets are used this is 1.0mg then 0.5mg one hour later, with Colchicine 0.5 to 0.6mg once or twice daily as prophylaxis. Prednisone or Prednisolone 30 to 40mg once daily (about 0.5mg/kg) for 5 to 10 days is an alternative. Allopurinol is started at 100mg once daily or less, and at 50mg once daily or less in CKD stage 3 or worse, then titrated every 4 weeks or so."),
 ("Safety and monitoring", "In moderate to severe renal impairment reduce the Colchicine dose and do not repeat an acute course within 14 days; in eGFR below 30 mL/min avoid NSAIDs. Titrate Allopurinol slowly in CKD with monitoring of renal function and serum urate every 4 to 6 weeks during titration, and screen for HLA-B*5801 in higher-risk ancestry groups because of severe hypersensitivity."),
],
"ACR-RA-19": [
 ("Recommendations", "Methotrexate is the preferred first-line conventional synthetic DMARD for active rheumatoid arthritis, used as monotherapy or the anchor of combination therapy, with short-term low-dose glucocorticoids as a bridge. Hydroxychloroquine and Sulfasalazine are alternatives in milder disease. Glucocorticoids should be used at the lowest possible dose for the shortest possible duration, and tapered when disease control is achieved."),
 ("Dosing", "Methotrexate 7.5 to 25mg ONCE WEEKLY, orally or subcutaneously, never daily, with Folic Acid 1mg daily; Hydroxychloroquine 200mg once daily, not exceeding 5mg/kg/day of actual body weight; Prednisolone for polymyalgia rheumatica is usually started at 12.5 to 25mg once daily and then tapered slowly, for example by 2.5mg every 4 weeks; Naproxen 500mg twice daily is a first-line NSAID in axial spondyloarthritis."),
 ("Safety and monitoring", "Methotrexate is contraindicated in pregnancy (FDA Category X), severe hepatic impairment and eGFR below 30 mL/min. NSAIDs reduce methotrexate clearance and can cause life-threatening bone marrow suppression and mucositis; low-dose NSAIDs need close monitoring. Check full blood count, liver enzymes and creatinine at baseline, every 2 to 4 weeks for the first 3 months, then every 8 to 12 weeks. Hydroxychloroquine requires a baseline retinal examination within the first year and annual screening after 5 years."),
],
"ACR-OA-20": [
 ("Recommendations", "Exercise, weight loss for those who are overweight, self-management and physiotherapy are first-line for all patients. Topical NSAIDs are strongly recommended for knee osteoarthritis and conditionally for hand osteoarthritis, and are preferred over oral NSAIDs in older adults. Intra-articular corticosteroid injection is effective short-term for flares. Opioids, including Tramadol, are not recommended for long-term use because harms exceed benefits."),
 ("Dosing", "Diclofenac 1% gel 4g to each affected knee up to four times daily (no more than 32g per day across all joints); oral NSAIDs at the lowest effective dose for the shortest time, for example Naproxen 250 to 500mg twice daily; Paracetamol up to 1g four times daily (maximum 4g per day)."),
 ("Safety and monitoring", "Avoid oral NSAIDs in patients with chronic kidney disease, heart failure, gastrointestinal bleeding risk or on anticoagulants; when they are essential add a proton pump inhibitor. Opioids increase the risk of falls, dependence and respiratory depression in older adults."),
],
"ACG-GERD-10": [
 ("Recommendations", "An 8-week course of a once-daily proton pump inhibitor is the therapy of choice for symptom relief and healing of erosive oesophagitis. Use the lowest effective dose for long-term maintenance and reassess the need periodically. Patients with Barrett's oesophagus need long-term acid suppression and periodic endoscopic surveillance. In eosinophilic oesophagitis a topical swallowed corticosteroid or an 8-week PPI trial is first-line."),
 ("Dosing", "Omeprazole 20mg or Pantoprazole 40mg once daily, taken 30 to 60 minutes before the first meal of the day, for 8 weeks; Budesonide 1mg twice daily as an oral viscous slurry (swallowed, not inhaled) with no food or drink for 30 minutes afterwards for eosinophilic oesophagitis."),
 ("Safety and monitoring", "Long-term high-dose PPI use is associated with hypomagnesaemia, vitamin B12 deficiency, C. difficile infection and reduced bone mineral density, so periodic review of serum magnesium and bone health is advised. Omeprazole reduces the activation of Clopidogrel through CYP2C19, so Pantoprazole is preferred. A PPI is co-prescribed for gastroprotection with an NSAID or an SSRI in patients at high risk of gastrointestinal bleeding."),
],
"ACG-IBD-21": [
 ("Recommendations", "For moderate to severe Crohn's disease early biologic therapy with an anti-TNF agent is first-line, with or without an immunomodulator. Screen for latent tuberculosis and hepatitis B before starting anti-TNF therapy. Thiopurines are used for maintenance in selected patients."),
 ("Dosing", "Infliximab 5mg/kg intravenously at weeks 0, 2 and 6 and then every 8 weeks; Adalimumab 160mg, 80mg two weeks later, then 40mg every other week; Azathioprine 2 to 2.5mg/kg/day (usually started at 50mg daily) or Mercaptopurine 1 to 1.5mg/kg/day."),
 ("Safety and monitoring", "Measure TPMT (or NUDT15) activity before starting a thiopurine and monitor the full blood count regularly; Azathioprine is contraindicated with Allopurinol because it potentiates myelosuppression. TNF inhibition can reactivate latent tuberculosis. Live vaccines should be avoided during immunosuppression."),
],
"ECCO-IBD-14": [
 ("Recommendations", "For mild to moderate ileocaecal Crohn's disease, oral controlled-release Budesonide is the preferred induction therapy because of its low systemic exposure. For mild to moderate ulcerative colitis, oral Mesalamine (5-aminosalicylate) is first-line for induction and maintenance. Thiopurines are used as steroid-sparing maintenance agents, and are also used in autoimmune hepatitis."),
 ("Dosing", "Budesonide 9mg once daily in the morning for 8 weeks, then tapered, for example 6mg daily for 2 weeks and 3mg daily for 2 weeks, before stopping; Mesalamine 2.4 to 4.8g daily in divided doses for induction of ulcerative colitis, and 2 to 2.4g once daily for maintenance; Azathioprine 50mg once daily started after confirming normal TPMT activity, increasing towards 2 to 2.5mg/kg/day."),
 ("Safety and monitoring", "Monitor the full blood count every 2 weeks for the first 2 months of Azathioprine and then at least every 3 months, and liver enzymes regularly. Monitor renal function annually on Mesalamine because of rare interstitial nephritis. Azathioprine must not be given with Allopurinol at full dose. Long-term steroids should be avoided because of bone loss, infection and adrenal suppression."),
],
"APA-MDD-22": [
 ("Recommendations", "Initial treatment of major depressive disorder is with an SSRI or SNRI, with psychotherapy alone or combined. Assess response at 4 to 8 weeks and change or augment treatment if there is less than a 25% improvement. Continue for at least 4 to 9 months after remission."),
 ("Dosing", "Sertraline 50mg once daily titrated to 50 to 200mg; Escitalopram 10 to 20mg once daily; Venlafaxine XR 75 to 225mg once daily; Duloxetine 30mg once daily for 1 week then 60mg once daily. In mild to moderate hepatic impairment start Sertraline at 25mg once daily and cap the dose at 50 to 100mg."),
 ("Safety and monitoring", "SSRIs and SNRIs must never be co-administered with MAOIs such as Phenelzine or Tranylcypromine because of fatal serotonin syndrome, and a 14-day washout is mandatory after MAOI discontinuation. Tramadol and Ondansetron add serotonergic risk. Citalopram and Escitalopram prolong the QTc interval dose-dependently, so Sertraline is preferred when QTc is borderline, with periodic ECG review. SSRIs combined with NSAIDs or Aspirin increase gastrointestinal bleeding and warrant a PPI. Duloxetine can raise blood pressure and liver enzymes and requires baseline and periodic monitoring."),
],
"APA-BIPOLAR-23": [
 ("Recommendations", "For acute mania use Lithium, Valproate or an atypical antipsychotic, with combination therapy in severe episodes. Lithium remains first-line for maintenance treatment. Avoid antidepressant monotherapy in bipolar disorder because of the risk of switching to mania."),
 ("Dosing", "Lithium is titrated to a serum level of 0.6 to 1.0 mEq/L (0.8 to 1.2 mEq/L in acute mania), measured 12 hours after the last dose and 5 to 7 days after each dose change; Olanzapine 5 to 20mg once daily; Quetiapine 400 to 800mg daily; Valproate 500 to 1500mg daily."),
 ("Safety and monitoring", "Lithium has a narrow therapeutic index and toxicity begins above 1.5 mEq/L. NSAIDs, ACE inhibitors, ARBs and thiazide diuretics reduce renal lithium clearance and precipitate toxicity. Monitor renal function, thyroid function and calcium every 3 to 6 months. Valproate is teratogenic and inhibits carbamazepine metabolism. Ensure adequate hydration and sodium intake."),
],
"AAN-EPILEPSY-24": [
 ("Recommendations", "For newly diagnosed focal epilepsy Lamotrigine, Levetiracetam or Oxcarbazepine are preferred for tolerability. Valproate is highly effective in generalised epilepsy but is avoided in women of childbearing potential. Start low and titrate slowly, and use a seizure diary to assess response."),
 ("Dosing", "Lamotrigine 25mg once daily for 2 weeks, increased slowly to 100 to 200mg twice daily (the dose is halved when combined with Valproate); Levetiracetam 250 to 500mg twice daily, and in renal impairment with eGFR 30 to 50 mL/min the dose is reduced, for example 250 to 750mg twice daily; Valproate 500 to 1500mg daily; Oxcarbazepine 300 to 600mg twice daily."),
 ("Safety and monitoring", "Valproate carries an FDA boxed warning for neural tube defects and major malformations in 1 to 2% of exposed pregnancies. Carbamazepine induces hepatic enzymes and reduces the effect of Warfarin, hormonal contraceptives and Quetiapine. Lamotrigine requires slow titration because of the risk of Stevens-Johnson syndrome. Tramadol and Bupropion lower the seizure threshold and should be avoided."),
],
"AAN-MIGRAINE-25": [
 ("Recommendations", "Triptans are recommended for moderate to severe migraine attacks and NSAIDs for mild to moderate attacks. Limit acute medication use to fewer than 10 days per month for triptans and fewer than 15 days per month for simple analgesics to prevent medication overuse headache. Offer preventive therapy for frequent or disabling attacks."),
 ("Dosing", "Sumatriptan 50 to 100mg orally at onset, repeated after 2 hours if needed up to 200mg in 24 hours, or 6mg subcutaneously up to 12mg in 24 hours; Rizatriptan 10mg. Prevention: Propranolol 40 to 120mg daily, Topiramate 25 to 100mg daily, or Amitriptyline 10 to 75mg at night."),
 ("Safety and monitoring", "Triptans are contraindicated in uncontrolled hypertension (BP above 160/100 mmHg), coronary artery disease, hemiplegic migraine, and prior stroke or TIA, and must not be given within 24 hours of an ergotamine-containing preparation. Propranolol should be avoided in asthma and COPD and used with pulse monitoring when heart rate is low. Topiramate is teratogenic and contraindicated in pregnancy."),
],
"AAN-MIGRAINE-18": [
 ("Recommendations", "The AAN evidence-based guidance supports triptans as first-line acute therapy for moderate to severe migraine and subcutaneous Sumatriptan for rapid relief or severe attacks including cluster headache. Preventive treatment is offered when attacks are frequent or disabling, with Propranolol among the best-supported options. In the emergency department a triptan can be combined with intravenous fluids and an antiemetic for the dehydrated patient."),
 ("Dosing", "Sumatriptan 50mg orally at onset, which may be repeated after 2 hours if needed; Sumatriptan 6mg subcutaneously at onset for severe migraine or cluster headache (maximum 12mg in 24 hours); Propranolol 40mg twice daily for prophylaxis, or 20mg twice daily when starting low in a patient with a borderline heart rate, and hold a dose if the pulse falls below 50 beats per minute; 1000 mL of intravenous normal saline is a typical rehydration volume."),
 ("Safety and monitoring", "Limit triptan use to a maximum of 9 days per month to prevent medication overuse headache. Triptans are contraindicated in coronary artery disease, uncontrolled hypertension and prior stroke. Check pulse before each Propranolol dose in patients with borderline bradycardia, and avoid Propranolol in asthma."),
],
"AAP-FEVER-26": [
 ("Recommendations", "Treat fever in children primarily for comfort rather than to normalise temperature. Paracetamol or Ibuprofen are appropriate; alternating or combining them routinely is not recommended. Infants under 3 months with fever require urgent medical assessment."),
 ("Dosing", "Paracetamol (Acetaminophen) 15mg/kg every 4 to 6 hours with a maximum of 5 doses in 24 hours; Ibuprofen 5 to 10mg/kg every 6 to 8 hours in children over 3 months of age who are well hydrated."),
 ("Safety and monitoring", "Aspirin and other salicylates are absolutely contraindicated in children and adolescents under 16 years with viral illness because of Reye's syndrome, which causes fulminant hepatic failure and encephalopathy. Avoid Ibuprofen in dehydration and renal impairment. Fluoroquinolones such as Ciprofloxacin and Levofloxacin are generally avoided under 18 years because of musculoskeletal toxicity."),
],
"AAP-NEONATE-27": [
 ("Recommendations", "Start phototherapy in neonates of 35 weeks gestation or more when the total serum bilirubin exceeds the hour-specific threshold on the AAP nomogram, adjusted for neurotoxicity risk factors. Escalate to intensive phototherapy and, if the bilirubin approaches the exchange threshold or there are signs of acute bilirubin encephalopathy, prepare for exchange transfusion. Support feeding and hydration."),
 ("Dosing", "Phototherapy is dosed by irradiance (30 microwatts/cm2/nm or more for intensive therapy) rather than by drug dose. Intravenous immunoglobulin 0.5 to 1g/kg is considered in isoimmune haemolytic disease."),
 ("Safety and monitoring", "Sulfonamides and Ceftriaxone should be avoided in neonates with hyperbilirubinaemia because they displace bilirubin from albumin, and Ceftriaxone with calcium-containing infusions is contraindicated in neonates. Repeat serum bilirubin every 4 to 24 hours according to the level and trend, and arrange follow-up after phototherapy for rebound."),
],
"ASCO-CHEMO-28": [
 ("Recommendations", "For highly emetogenic chemotherapy, such as cisplatin-based regimens, a combination of an NK1 receptor antagonist, a 5-HT3 receptor antagonist and Dexamethasone is recommended, with Olanzapine added as a fourth agent. For moderately emetogenic regimens a 5-HT3 antagonist plus Dexamethasone is given, with an NK1 antagonist for selected regimens."),
 ("Dosing", "Aprepitant 125mg on day 1 then 80mg on days 2 and 3; Ondansetron 8mg intravenously before chemotherapy (a single intravenous dose should not exceed 16mg); Dexamethasone 12mg on day 1 then 8mg on days 2 to 4; Olanzapine 5 to 10mg orally at night on days 1 to 4."),
 ("Safety and monitoring", "Ondansetron prolongs the QTc interval and should be avoided in patients with a known prolonged QTc above 450 ms, hypokalaemia or hypomagnesaemia; correct electrolytes and check an ECG first. Combining Ondansetron with SSRIs raises the risk of serotonin syndrome. Constipation and sedation are the most common adverse effects of these regimens."),
],
"ASCO-VTE-29": [
 ("Recommendations", "For cancer-associated venous thromboembolism, low molecular weight heparin, Apixaban, Rivaroxaban or Edoxaban are recommended for at least 6 months. In luminal gastrointestinal and genitourinary malignancies the bleeding risk of DOACs is higher, so LMWH is preferred. Ambulatory patients at high risk can be offered thromboprophylaxis."),
 ("Dosing", "Dalteparin 200 IU/kg subcutaneously once daily for the first month; Apixaban 10mg twice daily for 7 days then 5mg twice daily; Rivaroxaban 15mg twice daily for 21 days then 20mg once daily."),
 ("Safety and monitoring", "NSAIDs inhibit the renal tubular secretion of Methotrexate and cause severe accumulation, bone marrow aplasia, mucositis and hepatotoxicity, so the combination is contraindicated. Adjust anticoagulant dose for renal function and platelet count, and monitor for bleeding, particularly with concomitant antiplatelet therapy."),
],
"CDC-OPIOID-30": [
 ("Recommendations", "Non-opioid therapies are preferred for most chronic pain. When opioids are used, start at the lowest effective dose of immediate-release formulations, avoid increasing dosage to 90 morphine milligram equivalents per day or more without careful justification, and reassess benefits and harms within 1 to 4 weeks of starting. Offer naloxone when risk factors for overdose are present."),
 ("Dosing", "Morphine immediate-release 5 to 10mg orally every 4 hours as needed in opioid-naive adults, with lower doses in older adults and in renal impairment; calculate the total daily morphine milligram equivalent before every dose increase."),
 ("Safety and monitoring", "Concurrent opioids and benzodiazepines (Diazepam, Alprazolam, Lorazepam, Clonazepam) carry an FDA boxed warning for profound sedation, respiratory depression and death, and should be avoided. Avoid opioids in patients with severe respiratory disease, sleep apnoea, or significant renal impairment without dose reduction, and monitor for respiratory depression, particularly in people over 75."),
],
"NICE-PAIN-31": [
 ("Recommendations", "For chronic primary pain offer supervised group exercise, psychological therapy such as acceptance and commitment therapy or cognitive behavioural therapy, and consider an antidepressant. Do not offer paracetamol, NSAIDs, opioids, gabapentinoids, benzodiazepines or corticosteroids routinely for chronic primary pain."),
 ("Dosing", "Amitriptyline 10mg at night, increased gradually to a maximum of 75mg; Duloxetine 30mg once daily increasing to 60mg once daily; Sertraline and Citalopram are alternatives when other antidepressants are unsuitable."),
 ("Safety and monitoring", "Pregabalin and Gabapentin are controlled or monitored drugs with misuse and dependence potential and are not first-line. Review antidepressant treatment for efficacy and adverse effects and withdraw gradually. Amitriptyline is anticholinergic and needs caution in older adults and in patients with cardiac conduction abnormalities."),
],
"RCOG-PREG-32": [
 ("Recommendations", "Offer antihypertensive treatment in pregnancy when blood pressure is 140/90 mmHg or above, targeting a blood pressure of 135/85 mmHg or lower. Labetalol is the first-line agent; Nifedipine and Methyldopa are alternatives. Severe pre-eclampsia is treated with intravenous Magnesium Sulfate to prevent eclamptic seizures, with close maternal and fetal surveillance."),
 ("Dosing", "Labetalol 100 to 200mg twice daily orally titrated to response (typically up to 800mg daily in this summary); Nifedipine modified-release 10 to 20mg twice daily; Methyldopa 250mg three times daily; Magnesium Sulfate 4g intravenously over 5 to 15 minutes then 1g per hour."),
 ("Safety and monitoring", "ACE inhibitors (Lisinopril, Ramipril) and ARBs (Losartan, Valsartan) are contraindicated in pregnancy because they cause fetal renal tubular dysgenesis, oligohydramnios, skull hypoplasia and neonatal renal failure. Valproate, Methotrexate, Warfarin and Isotretinoin are teratogens. Switch women who become pregnant on an ACE inhibitor or ARB to an alternative immediately, and avoid beta-blockers with asthma."),
],
"WHO-GDM-33": [
 ("Recommendations", "Diagnose gestational diabetes on a 75g oral glucose tolerance test when fasting glucose is 5.1 mmol/L (92 mg/dL) or above, the 1-hour value is 10.0 mmol/L or above, or the 2-hour value is 8.5 mmol/L or above. Start with dietary modification and physical activity, and add pharmacological treatment if glycaemic targets are not met within 1 to 2 weeks."),
 ("Dosing", "Insulin (Isophane/NPH insulin or Insulin Aspart) is the first-choice drug; Metformin may be used where insulin is unavailable or declined, after counselling that it crosses the placenta. Titrate insulin to fasting glucose below 5.3 mmol/L and 1-hour postprandial glucose below 7.8 mmol/L."),
 ("Safety and monitoring", "Glibenclamide (Glyburide) is not recommended because of neonatal hypoglycaemia. Monitor fetal growth and offer postnatal glucose testing 6 to 13 weeks after delivery because of the long-term risk of type 2 diabetes."),
],
"NICE-PALL-34": [
 ("Recommendations", "In the last days of life anticipatory prescribing of subcutaneous medicines for pain, agitation, breathlessness, nausea and respiratory secretions should be in place, and the route should be subcutaneous when the oral route is no longer possible. Review the need for each medicine daily and stop medicines that no longer provide benefit."),
 ("Dosing", "Morphine 2.5 to 5mg subcutaneously every 4 hours as needed, or a continuous subcutaneous infusion by syringe driver; Midazolam 2.5 to 5mg subcutaneously for agitation; Haloperidol 0.5 to 1.5mg subcutaneously for nausea or delirium; Hyoscine butylbromide 20mg subcutaneously for respiratory secretions."),
 ("Safety and monitoring", "In renal failure with eGFR below 30 mL/min Morphine active metabolites (morphine-6-glucuronide) accumulate and cause respiratory depression and neuro-excitation, so Alfentanil or Oxycodone are preferred. Reduce doses in frail patients and monitor respiratory rate and sedation."),
],
"BAD-ACNE-35": [
 ("Recommendations", "For mild to moderate acne offer a topical retinoid with benzoyl peroxide; for moderate to severe acne add an oral tetracycline for 3 to 6 months, never as monotherapy and without a topical agent. Oral isotretinoin is reserved for severe or scarring acne or after failure of other treatments, under specialist supervision."),
 ("Dosing", "Doxycycline 100mg once daily or Lymecycline 408mg once daily for 3 to 6 months with Adapalene 0.1% gel; Isotretinoin 0.5 to 1.0mg/kg/day for 16 to 24 weeks."),
 ("Safety and monitoring", "Isotretinoin is absolutely contraindicated in pregnancy (FDA Category X) and active hepatic disease; it requires a negative pregnancy test before each monthly supply and effective contraception. Tetracyclines are contraindicated in children under 8 years and in pregnancy. Monitor liver function and lipids during isotretinoin therapy."),
],
}

# Base summaries for the five guidelines that were cited by benchmark scenarios but missing from the corpus.
NEW_DOCS = {
"ACR-GOUT-21": dict(
    specialty="Rheumatology", year=2024,
    title="ACR Guideline for the Management of Gout",
    issuing_body="American College of Rheumatology (ACR)",
    url="https://www.rheumatology.org/Practice-Quality/Clinical-Support/Clinical-Practice-Guidelines/Gout",
    text="Acute gout flare: low-dose Colchicine (1.2mg then 0.6mg one hour later), NSAIDs or oral glucocorticoids (Prednisone 30-40mg daily for 5-10 days) are first-line. Long-term urate-lowering therapy: start Allopurinol at 100mg daily or less (50mg or less in CKD stage 3 or worse), titrate to serum urate below 6 mg/dL, with anti-inflammatory prophylaxis for 3-6 months. In renal impairment reduce the Colchicine dose and do not repeat a course within 14 days."),
"ECCO-IBD-14": dict(
    specialty="Gastroenterology", year=2024,
    title="ECCO Guidelines on Therapeutics in Crohn's Disease and Ulcerative Colitis",
    issuing_body="European Crohn's and Colitis Organisation (ECCO)",
    url="https://www.ecco-ibd.eu/publications/ecco-guidelines-science.html",
    text="Mild to moderate ileocaecal Crohn's disease: Budesonide 9mg once daily for 8 weeks then taper. Mild to moderate ulcerative colitis: oral Mesalamine 2.4-4.8g daily for induction and 2-2.4g daily for maintenance, with annual renal function monitoring. Thiopurine maintenance: Azathioprine 2-2.5mg/kg/day after confirming normal TPMT activity, with regular blood count monitoring; contraindicated with Allopurinol."),
"AAN-MIGRAINE-18": dict(
    specialty="Neurology", year=2024,
    title="AAN Evidence-Based Guideline: Acute Treatment and Prophylaxis of Migraine",
    issuing_body="American Academy of Neurology (AAN)",
    url="https://www.aan.com/Guidelines/home/GuidelineListing",
    text="Acute migraine: Sumatriptan 50mg orally at onset (repeat after 2 hours if needed) or 6mg subcutaneously for severe attacks and cluster headache. Prophylaxis: Propranolol 40mg twice daily; use low starting doses and pulse monitoring when heart rate is borderline. Limit triptans to 9 days per month to prevent medication overuse headache. Triptans are contraindicated in coronary disease, uncontrolled hypertension and prior stroke."),
"IDSA-UTI-09": dict(
    specialty="Infectious Diseases", year=2024,
    title="IDSA Guidelines for Acute Uncomplicated Cystitis and Pyelonephritis",
    issuing_body="Infectious Diseases Society of America (IDSA)",
    url="https://www.idsociety.org/practice-guideline/uncomplicated-cystitis-and-pyelonephritis/",
    text="Uncomplicated cystitis in non-pregnant women: Nitrofurantoin monohydrate/macrocrystals 100mg twice daily for 5 days. Uncomplicated pyelonephritis: oral Ciprofloxacin 500mg twice daily for 7 days where fluoroquinolone resistance is low. Reduce the Ciprofloxacin dose in renal impairment, avoid Nitrofurantoin when eGFR is below 30 mL/min, and avoid fluoroquinolones in QTc prolongation."),
"ATA-THY-25": dict(
    specialty="Endocrinology", year=2025,
    title="ATA Guidelines for the Treatment of Hypothyroidism",
    issuing_body="American Thyroid Association (ATA)",
    url="https://www.thyroid.org/professionals/ata-professional-guidelines/",
    text="Levothyroxine monotherapy is standard for primary hypothyroidism, dose titrated to a normal TSH. Typical starting dose 75 micrograms once daily in the morning on an empty stomach; 25-50 micrograms in older adults or cardiac disease. Repeat TSH 6-8 weeks after dose changes. Separate calcium and iron supplements from Levothyroxine by at least 4 hours."),
}
