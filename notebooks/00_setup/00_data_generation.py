# Databricks notebook source
# MAGIC %md
# MAGIC # Clinical trial synthetic dataset (dbldatagen)
# MAGIC
# MAGIC This notebook builds a **six-table** oncology-style clinical trial dataset in Delta with **referential integrity**:
# MAGIC trials → patients → (adverse_events, lab_results); plus **protocol_amendments** and **site_performance** keyed to trials.
# MAGIC
# MAGIC **Workflow:** generate `trials`, persist and **collect `trial_id` values**; generate child tables using `values=[...], random=True` for FK columns; for AE, attach `trial_id` by joining to `patients`. **Protocol amendment** rows include long **rationale_text** (primary RAG-style target).

# COMMAND ----------

# MAGIC %pip install -U -qqqq dbldatagen databricks-sdk
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, DateType, DoubleType, IntegerType, StringType

from dbldatagen import DataGenerator

dbutils.widgets.text("catalog", "eswanson_demo", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("llm_endpoint", "databricks-meta-llama-3-3-70b-instruct", "LLM Endpoint")
dbutils.widgets.dropdown("force_regenerate", "false", ["true", "false"], "Force Regenerate Rationale")

catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()
llm_endpoint = dbutils.widgets.get("llm_endpoint").strip()
force_regen = dbutils.widgets.get("force_regenerate").strip().lower() == "true"

if not catalog:
    raise ValueError("catalog widget must be non-empty")


def fq(t: str) -> str:
    """Three-part name with quoting for SQL / spark.table."""
    return f"`{catalog}`.`{schema}`.`{t}`"


def save_tbl(t: str) -> str:
    """Unquoted three-part name for saveAsTable."""
    return f"{catalog}.{schema}.{t}"


# Do not CREATE CATALOG from SQL: on Default Storage accounts it often fails with
# INVALID_STATE / managed location. Create the catalog in Catalog Explorer first.
_existing_catalogs = {row[0] for row in spark.sql("SHOW CATALOGS").collect()}
if catalog not in _existing_catalogs:
    raise ValueError(
        f"Catalog {catalog!r} is missing or not visible to this cluster. "
        "Create it in Catalog Explorer (or grant access), then re-run. "
        "Do not rely on CREATE CATALOG from this notebook."
    )
spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`")
spark.sql(f"USE CATALOG `{catalog}`")
spark.sql(f"USE SCHEMA `{schema}`")

print(f"Writing to {catalog}.{schema}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. `trials` (~5,000 rows)
# MAGIC
# MAGIC Master trial dimension: NCT-style identifiers, weighted phase/indication/sponsor/status/endpoints, enrollment, and design flags.

# COMMAND ----------

N_TRIALS = 5000
PART_TRIALS = 8

trials_spec = (
    DataGenerator(
        spark,
        name="trials",
        rows=N_TRIALS,
        partitions=PART_TRIALS,
        randomSeed=42,
        randomSeedMethod="fixed",
    )
    .withColumn(
        "trial_num",
        IntegerType(),
        minValue=10_000_001,
        maxValue=99_999_999,
        uniqueValues=N_TRIALS,
    )
    .withColumn(
        "trial_id",
        StringType(),
        expr="concat('NCT', lpad(cast(trial_num as string), 8, '0'))",
        baseColumn="trial_num",
    )
    .withColumn(
        "phase",
        StringType(),
        values=["Phase I", "Phase II", "Phase III", "Phase IV"],
        weights=[10, 30, 45, 15],
        random=True,
    )
    .withColumn(
        "indication",
        StringType(),
        values=[
            "NSCLC",
            "DLBCL",
            "AML",
            "CRC",
            "Breast Cancer",
            "Melanoma",
            "GBM",
        ],
        weights=[20, 15, 12, 18, 20, 10, 5],
        random=True,
    )
    .withColumn(
        "sponsor",
        StringType(),
        values=[
            "Pfizer",
            "Roche",
            "Novartis",
            "AstraZeneca",
            "BMS",
            "MSD",
            "Lilly",
        ],
        weights=[14, 14, 14, 14, 14, 15, 15],
        random=True,
    )
    .withColumn(
        "status",
        StringType(),
        values=[
            "Recruiting",
            "Active Not Recruiting",
            "Completed",
            "Terminated",
            "Withdrawn",
        ],
        weights=[20, 25, 40, 12, 3],
        random=True,
    )
    .withColumn(
        "primary_endpoint",
        StringType(),
        values=["OS", "PFS", "ORR", "DFS", "EFS", "TTR"],
        weights=[25, 30, 20, 12, 8, 5],
        random=True,
    )
    .withColumn(
        "start_year", IntegerType(), minValue=2015, maxValue=2024, random=True
    )
    .withColumn(
        "enrollment_target",
        IntegerType(),
        minValue=30,
        maxValue=2400,
        random=True,
    )
    # dbldatagen BooleanType + values=[True,False] emits CASE ... ELSE values[-1] typed as STRING on Spark 3.5+.
    # Generate 0/1 then cast to boolean after build.
    .withColumn(
        "_bm_rnd",
        IntegerType(),
        minValue=0,
        maxValue=1,
        random=True,
    )
    .withColumn(
        "prior_therapy_required",
        StringType(),
        values=["platinum", "taxane", "anti-PD1", "VEGF", "none"],
        weights=[20, 15, 20, 15, 30],
        random=True,
    )
)

df_trials = trials_spec.build().drop("trial_num")
df_trials = (
    df_trials.withColumn(
        "has_biomarker_stratification",
        (F.col("_bm_rnd") == F.lit(1)).cast(BooleanType()),
    )
    .drop("_bm_rnd")
    .withColumn(
        "has_biomarker_stratification",
        F.when(F.rand(44) < F.lit(0.1), F.lit(None).cast(BooleanType())).otherwise(
            F.col("has_biomarker_stratification")
        ),
    )
)
df_trials.write.mode("overwrite").format("delta").option("overwriteSchema", "true").saveAsTable(
    save_tbl("trials")
)

trial_ids = [r["trial_id"] for r in spark.table(fq("trials")).select("trial_id").collect()]
assert len(trial_ids) == N_TRIALS
print(f"trials: {len(trial_ids)} trial_ids materialized")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice — `trials`
# MAGIC
# MAGIC - **NCT identifiers** are deterministic in shape (`NCT` + 8 digits) with **unique** numeric cores via `uniqueValues`, avoiding template collisions.
# MAGIC - **Weighted categoricals** mimic real portfolio skew (e.g. Phase III-heavy, mixed sponsors/indications).
# MAGIC - **`has_biomarker_stratification`** is ~10% null (post-build) so null-aware analytics still apply; dbldatagen `percentNulls` on booleans is avoided due to Spark type rules.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. `patients` (~50,000 rows)
# MAGIC
# MAGIC **`trial_id`** samples from the persisted **`trials.trial_id`** list so every patient references a real trial.

# COMMAND ----------

N_PATIENTS = 50_000
PART_PAT = 16

patients_spec = (
    DataGenerator(
        spark,
        name="patients",
        rows=N_PATIENTS,
        partitions=PART_PAT,
        randomSeed=43,
        randomSeedMethod="fixed",
    )
    .withColumn(
        "patient_seq",
        IntegerType(),
        minValue=1,
        maxValue=200_000_000,
        uniqueValues=N_PATIENTS,
    )
    .withColumn(
        "patient_id",
        StringType(),
        expr="concat('PAT-', lpad(cast(patient_seq as string), 8, '0'))",
        baseColumn="patient_seq",
    )
    .withColumn("trial_id", StringType(), values=trial_ids, random=True)
    .withColumn(
        "arm",
        StringType(),
        values=["Treatment A", "Treatment B", "Control"],
        weights=[35, 35, 30],
        random=True,
    )
    .withColumn("age", IntegerType(), minValue=25, maxValue=85, random=True)
    .withColumn(
        "sex", StringType(), values=["M", "F"], weights=[48, 52], random=True
    )
    .withColumn(
        "ecog_score",
        IntegerType(),
        values=[0, 1, 2, 3],
        weights=[25, 45, 25, 5],
        random=True,
    )
    .withColumn(
        "prior_lines_of_therapy",
        IntegerType(),
        minValue=0,
        maxValue=5,
        random=True,
    )
    .withColumn(
        "enrollment_date",
        DateType(),
        begin="2015-01-01",
        end="2024-12-31",
        random=True,
    )
    .withColumn(
        "discontinuation_reason",
        StringType(),
        values=[
            "Completed",
            "Adverse Event",
            "Disease Progression",
            "Withdrawal",
            "Lost to Follow-up",
        ],
        weights=[35, 20, 25, 12, 8],
        random=True,
        percentNulls=0.3,
    )
    .withColumn(
        "overall_survival_days",
        IntegerType(),
        minValue=30,
        maxValue=1500,
        random=True,
    )
    .withColumn(
        "progression_free_survival_days",
        IntegerType(),
        minValue=15,
        maxValue=800,
        random=True,
    )
)

df_patients = patients_spec.build().drop("patient_seq")
df_patients.write.mode("overwrite").format("delta").option("overwriteSchema", "true").saveAsTable(
    save_tbl("patients")
)

patient_ids = [r["patient_id"] for r in spark.table(fq("patients")).select("patient_id").collect()]
patient_trial = spark.table(fq("patients")).select("patient_id", "trial_id")
print(f"patients: {len(patient_ids)} patient_ids materialized")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice — `patients`
# MAGIC
# MAGIC - **FK integrity** to `trials` is enforced by **`values=trial_ids_list`** (the canonical pattern when dbldatagen cannot declare SQL FKs).
# MAGIC - **Survival and PFS** are independent random ranges—downstream joins can still expose realistic *ordering* (PFS ≤ OS) if you add a transform later.
# MAGIC - **`discontinuation_reason`** combines weighted reasons with **`percentNulls=0.3`** for censored / ongoing-style rows.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. `adverse_events` (~300,000 rows)
# MAGIC
# MAGIC **`patient_id`** samples from persisted patients; **`trial_id`** is joined from **`patients`** so it always matches the patient’s trial.

# COMMAND ----------

N_AE = 300_000
PART_AE = 24

AE_TERMS = [
    "Nausea",
    "Fatigue",
    "Neutropenia",
    "Anemia",
    "Thrombocytopenia",
    "Diarrhea",
    "Rash",
    "Peripheral Neuropathy",
    "Hepatotoxicity",
    "Pneumonitis",
    "Febrile Neutropenia",
    "Alopecia",
    "Mucositis",
    "Hypertension",
    "Hand-Foot Syndrome",
    "Arthralgias",
    "Myalgias",
    "Infusion Reaction",
    "Hypothyroidism",
    "Colitis",
]

ae_spec = (
    DataGenerator(
        spark,
        name="adverse_events",
        rows=N_AE,
        partitions=PART_AE,
        randomSeed=45,
        randomSeedMethod="fixed",
    )
    .withColumn(
        "ae_id",
        IntegerType(),
        minValue=1,
        maxValue=2_000_000_000,
        uniqueValues=N_AE,
    )
    .withColumn("patient_id", StringType(), values=patient_ids, random=True)
    .withColumn("ae_term", StringType(), values=AE_TERMS, random=True)
    .withColumn(
        "soc",
        StringType(),
        expr="""
            CASE ae_term
                WHEN 'Nausea' THEN 'Gastrointestinal'
                WHEN 'Diarrhea' THEN 'Gastrointestinal'
                WHEN 'Mucositis' THEN 'Gastrointestinal'
                WHEN 'Colitis' THEN 'Gastrointestinal'
                WHEN 'Fatigue' THEN 'General'
                WHEN 'Febrile Neutropenia' THEN 'General'
                WHEN 'Alopecia' THEN 'General'
                WHEN 'Neutropenia' THEN 'Blood'
                WHEN 'Anemia' THEN 'Blood'
                WHEN 'Thrombocytopenia' THEN 'Blood'
                WHEN 'Rash' THEN 'Skin'
                WHEN 'Hand-Foot Syndrome' THEN 'Skin'
                WHEN 'Peripheral Neuropathy' THEN 'Nervous System'
                WHEN 'Hepatotoxicity' THEN 'Hepatobiliary'
                WHEN 'Pneumonitis' THEN 'Respiratory'
                WHEN 'Hypertension' THEN 'Vascular'
                WHEN 'Arthralgias' THEN 'Musculoskeletal'
                WHEN 'Myalgias' THEN 'Musculoskeletal'
                WHEN 'Infusion Reaction' THEN 'Immune'
                WHEN 'Hypothyroidism' THEN 'Endocrine'
                ELSE 'General'
            END
        """,
        baseColumn="ae_term",
    )
    .withColumn(
        "grade",
        IntegerType(),
        values=[1, 2, 3, 4, 5],
        weights=[30, 30, 25, 12, 3],
        random=True,
    )
    .withColumn(
        "relatedness",
        StringType(),
        values=["Related", "Possibly Related", "Not Related"],
        weights=[30, 40, 30],
        random=True,
    )
    .withColumn("onset_day", IntegerType(), minValue=1, maxValue=365, random=True)
    .withColumn(
        "resolution_day",
        IntegerType(),
        expr="CASE WHEN rand() < 0.25 THEN NULL ELSE onset_day + cast(floor(1 + rand() * 120) as int) END",
        baseColumn="onset_day",
    )
    .withColumn(
        "action_taken",
        StringType(),
        values=[
            "None",
            "Dose Reduced",
            "Dose Delayed",
            "Drug Withdrawn",
            "Concomitant Medication",
        ],
        random=True,
    )
    .withColumn(
        "_led_disc_rnd",
        IntegerType(),
        values=[1, 0],
        weights=[10, 90],
        random=True,
    )
)

df_ae = ae_spec.build().join(patient_trial, "patient_id", "inner")
df_ae = df_ae.withColumn(
    "led_to_discontinuation",
    (F.col("_led_disc_rnd") == F.lit(1)).cast(BooleanType()),
).drop("_led_disc_rnd")
df_ae.write.mode("overwrite").format("delta").option("overwriteSchema", "true").saveAsTable(
    save_tbl("adverse_events")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice — `adverse_events`
# MAGIC
# MAGIC - **MedDRA-style term → SOC** is enforced with a deterministic **`CASE`** on `ae_term`, keeping terminology coherent for grouping and safety summaries.
# MAGIC - **`resolution_day`** depends on **`onset_day`** and is **nullable** (~25%) to simulate unresolved events.
# MAGIC - **`trial_id`** is **joined**, not independently sampled—this is the cleanest way to keep **(patient_id, trial_id)** consistent.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. `lab_results` (~500,000 rows)
# MAGIC
# MAGIC Time-series style rows: multiple **`visit_day`** values per patient; **`value` / `unit` / reference range** follow **`test_name`**.

# COMMAND ----------

N_LABS = 500_000
PART_LABS = 32

LAB_TESTS = [
    "ALT",
    "AST",
    "Creatinine",
    "WBC",
    "Hemoglobin",
    "Platelet Count",
    "Albumin",
    "Bilirubin",
    "LDH",
    "ALP",
]

labs_spec = (
    DataGenerator(
        spark,
        name="lab_results",
        rows=N_LABS,
        partitions=PART_LABS,
        randomSeed=47,
        randomSeedMethod="fixed",
    )
    .withColumn(
        "lab_id",
        IntegerType(),
        minValue=1,
        maxValue=5_000_000_000,
        uniqueValues=N_LABS,
    )
    .withColumn("patient_id", StringType(), values=patient_ids, random=True)
    .withColumn("visit_day", IntegerType(), minValue=1, maxValue=365, random=True)
    .withColumn("test_name", StringType(), values=LAB_TESTS, random=True)
    .withColumn(
        "value",
        DoubleType(),
        expr="""
            CASE test_name
                WHEN 'ALT' THEN 8 + rand() * 92
                WHEN 'AST' THEN 10 + rand() * 90
                WHEN 'Creatinine' THEN 0.6 + rand() * 3.4
                WHEN 'WBC' THEN 3 + rand() * 12
                WHEN 'Hemoglobin' THEN 8 + rand() * 8
                WHEN 'Platelet Count' THEN 50 + rand() * 450
                WHEN 'Albumin' THEN 2.5 + rand() * 2.5
                WHEN 'Bilirubin' THEN 0.2 + rand() * 3.8
                WHEN 'LDH' THEN 100 + rand() * 500
                WHEN 'ALP' THEN 40 + rand() * 360
            END
        """,
        baseColumn="test_name",
    )
    .withColumn(
        "unit",
        StringType(),
        expr="""
            CASE test_name
                WHEN 'ALT' THEN 'U/L'
                WHEN 'AST' THEN 'U/L'
                WHEN 'Creatinine' THEN 'mg/dL'
                WHEN 'WBC' THEN '10^9/L'
                WHEN 'Hemoglobin' THEN 'g/dL'
                WHEN 'Platelet Count' THEN '10^9/L'
                WHEN 'Albumin' THEN 'g/dL'
                WHEN 'Bilirubin' THEN 'mg/dL'
                WHEN 'LDH' THEN 'U/L'
                WHEN 'ALP' THEN 'U/L'
            END
        """,
        baseColumn="test_name",
    )
    .withColumn(
        "reference_range_low",
        DoubleType(),
        expr="""
            CASE test_name
                WHEN 'ALT' THEN 7.0
                WHEN 'AST' THEN 8.0
                WHEN 'Creatinine' THEN 0.7
                WHEN 'WBC' THEN 4.0
                WHEN 'Hemoglobin' THEN 12.0
                WHEN 'Platelet Count' THEN 150.0
                WHEN 'Albumin' THEN 3.5
                WHEN 'Bilirubin' THEN 0.1
                WHEN 'LDH' THEN 140.0
                WHEN 'ALP' THEN 44.0
            END
        """,
        baseColumn="test_name",
    )
    .withColumn(
        "reference_range_high",
        DoubleType(),
        expr="""
            CASE test_name
                WHEN 'ALT' THEN 55.0
                WHEN 'AST' THEN 40.0
                WHEN 'Creatinine' THEN 1.3
                WHEN 'WBC' THEN 11.0
                WHEN 'Hemoglobin' THEN 17.5
                WHEN 'Platelet Count' THEN 400.0
                WHEN 'Albumin' THEN 5.0
                WHEN 'Bilirubin' THEN 1.2
                WHEN 'LDH' THEN 280.0
                WHEN 'ALP' THEN 147.0
            END
        """,
        baseColumn="test_name",
    )
    .withColumn(
        "flag", StringType(), values=["H", "L", "N"], weights=[15, 15, 70], random=True
    )
)

df_labs = labs_spec.build()
df_labs.write.mode("overwrite").format("delta").option("overwriteSchema", "true").saveAsTable(
    save_tbl("lab_results")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice — `lab_results`
# MAGIC
# MAGIC - **Lab value realism** is carried by **`expr` CASE** branches keyed on **`test_name`**, with **paired units and reference ranges**—better than a single flat `DoubleType` range for all analytes.
# MAGIC - **`flag` (H/L/N)** uses explicit weights so most results look “normal” while still surfacing abnormalities for monitoring use cases.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. `protocol_amendments` (~2,000 rows)
# MAGIC
# MAGIC **`rationale_text`** is generated by an LLM via `ai_query()` to produce 800-1,200 word protocol sections
# MAGIC per amendment. Each prompt is grounded in the trial's phase, indication, and sponsor so the RAG corpus
# MAGIC contains enough depth and variation to meaningfully differentiate retrieval strategies.
# MAGIC
# MAGIC **Prerequisite:** A foundation-model serving endpoint (default `databricks-meta-llama-3-3-70b-instruct`).
# MAGIC Set widget `llm_endpoint` to override. First run generates text and writes to Delta; subsequent runs
# MAGIC skip LLM calls unless `force_regenerate = true`.

# COMMAND ----------

N_AMEND = 2000
PART_AMEND = 8

TYPE_GUIDANCE = {
    "Eligibility Criteria": (
        "Focus on revised inclusion/exclusion criteria: specific biomarker thresholds "
        "(PD-L1 TPS, TMB cutoffs, HER2 status), prior therapy line counts and washout periods, "
        "ECOG performance status changes, organ function thresholds with lab values "
        "(e.g., ALT/AST <= 3x ULN, creatinine clearance >= 30 mL/min). Include one nuanced "
        "eligibility change such as allowing stable brain metastases if asymptomatic >= 4 weeks, "
        "or permitting prior autoimmune conditions with specific restrictions. Cite regulatory "
        "feedback or competitor trial data motivating the change."
    ),
    "Dose Modification": (
        "Detail dose hold, reduction, and re-escalation rules with specific mg/kg or mg/m2 values. "
        "Include monitoring schedules (e.g., LFTs every 2 weeks for 12 weeks, then monthly). "
        "Describe overlapping toxicity management when combining agents. Reference specific "
        "AE terms (neutropenia, hepatotoxicity, peripheral neuropathy) with CTCAE grade thresholds "
        "triggering each action. Note where DSMB recommendations and site-level observations may conflict."
    ),
    "Endpoint Change": (
        "Describe changes to primary or secondary endpoints: switching from investigator-assessed "
        "to centrally-reviewed ORR, adding PRO/QoL measures, modifying the statistical testing "
        "hierarchy. Include the rationale from interim analysis results without unblinding. "
        "Discuss how the change affects the estimand and the interpretation of previously collected data."
    ),
    "Safety Update": (
        "Detail enhanced monitoring for specific immune-mediated adverse events: pneumonitis, "
        "colitis, hepatitis, nephritis, endocrinopathies. Include corticosteroid taper protocols "
        "with specific doses and durations. Reference recent safety signals from post-marketing "
        "surveillance or competitor trials. Describe the SUSAR reporting updates "
        "and investigator notification timelines."
    ),
    "Statistical Plan": (
        "Cover interim analysis timing recalculation, alpha spending function adjustments "
        "(e.g., Lan-DeMets O'Brien-Fleming), sample size re-estimation based on observed event "
        "rates, and sensitivity analysis additions. Discuss information fraction targets and "
        "the impact of slower enrollment on power. Include subgroup analysis "
        "plans and multiplicity adjustments."
    ),
    "Administrative": (
        "Cover vendor transitions (CRO, central lab, IVRS/IWRS changes), updated site lists "
        "and PI changes, supply chain logistics for investigational product, "
        "data management platform migrations, and regulatory submission timeline updates. "
        "Include audit-readiness documentation requirements."
    ),
}


@F.udf(StringType())
def _rationale_prompt(atype, aid, phase, indication, sponsor, prior_therapy):
    """Build an LLM prompt that generates a rich protocol amendment rationale section."""
    guidance = TYPE_GUIDANCE.get(atype, "Describe the amendment rationale with clinical detail.")
    return (
        "You are a regulatory medical writer drafting the rationale section of a clinical trial "
        "protocol amendment. Write detailed, realistic protocol language that a clinical "
        "operations team would review.\n\n"
        f"TRIAL CONTEXT:\n"
        f"- Phase: {phase}\n"
        f"- Indication: {indication}\n"
        f"- Sponsor: {sponsor}\n"
        f"- Prior therapy requirement: {prior_therapy}\n"
        f"- Amendment type: {atype}\n"
        f"- Amendment ID: {aid}\n\n"
        f"WRITING INSTRUCTIONS:\n{guidance}\n\n"
        "REQUIREMENTS:\n"
        "- Write 4-6 paragraphs totaling 800-1200 words\n"
        "- Use formal protocol language with specific clinical details\n"
        "- Include at least one point of nuance or tension (e.g., conflicting evidence, "
        "regional regulatory differences, risk-benefit tradeoffs)\n"
        "- Reference specific drug names, doses, lab thresholds, and timelines\n"
        "- Do NOT include headers, bullet points, or markdown formatting -- write flowing prose\n"
        "- Write ONLY the rationale text, nothing else"
    )


pa_spec = (
    DataGenerator(
        spark,
        name="protocol_amendments",
        rows=N_AMEND,
        partitions=PART_AMEND,
        randomSeed=49,
        randomSeedMethod="fixed",
    )
    .withColumn(
        "amendment_id",
        IntegerType(),
        minValue=1,
        maxValue=50_000_000,
        uniqueValues=N_AMEND,
    )
    .withColumn("trial_id", StringType(), values=trial_ids, random=True)
    .withColumn(
        "amendment_date",
        DateType(),
        begin="2015-01-01",
        end="2024-12-31",
        random=True,
    )
    .withColumn(
        "amendment_type",
        StringType(),
        values=[
            "Eligibility Criteria",
            "Dose Modification",
            "Endpoint Change",
            "Safety Update",
            "Statistical Plan",
            "Administrative",
        ],
        random=True,
    )
    .withColumn(
        "version_number", IntegerType(), minValue=1, maxValue=8, random=True
    )
)

df_pa = pa_spec.build()

# Cache check: skip LLM generation if table already has rich rationale_text
_skip_llm = False
if not force_regen:
    from pyspark.sql.utils import AnalysisException
    try:
        _existing = spark.table(save_tbl("protocol_amendments"))
        _avg_len = _existing.select(F.avg(F.length("rationale_text"))).first()[0] or 0
        if _avg_len > 500:
            print(f"protocol_amendments already has rich rationale_text (avg {_avg_len:.0f} chars). "
                  "Skipping LLM generation. Set force_regenerate=true to regenerate.")
            _skip_llm = True
    except AnalysisException:
        pass  # table doesn't exist yet -- will generate it

if not _skip_llm:
    # Join with trial metadata so each rationale is grounded in its trial context
    _trials_meta = spark.table(fq("trials")).select(
        "trial_id", "phase", "indication", "sponsor", "prior_therapy_required"
    )
    df_pa = df_pa.join(_trials_meta, "trial_id", "left")
    df_pa = df_pa.withColumn(
        "_prompt",
        _rationale_prompt(
            F.col("amendment_type"), F.col("amendment_id"),
            F.col("phase"), F.col("indication"),
            F.col("sponsor"), F.col("prior_therapy_required"),
        ),
    )
    print(f"Generating rationale_text via ai_query('{llm_endpoint}') for {N_AMEND} amendments. "
          "This may take 10-20 minutes...")
    df_pa = df_pa.withColumn(
        "rationale_text", F.expr(f"ai_query('{llm_endpoint}', _prompt)")
    ).drop("_prompt", "phase", "indication", "sponsor", "prior_therapy_required")
    df_pa.write.mode("overwrite").format("delta").option("overwriteSchema", "true").saveAsTable(
        save_tbl("protocol_amendments")
    )
    _avg = spark.table(save_tbl("protocol_amendments")).select(
        F.avg(F.length("rationale_text"))
    ).first()[0]
    print(f"protocol_amendments: {N_AMEND} rows written, avg rationale_text length: {_avg:.0f} chars")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice — `protocol_amendments`
# MAGIC
# MAGIC - **`rationale_text`** is **LLM-generated** (800-1,200 words each) with clinical detail: drug names, doses, lab thresholds, regulatory context, and nuanced reasoning. This creates a RAG corpus where retrieval strategies genuinely differentiate.
# MAGIC - Each rationale is **grounded in its trial's metadata** (phase, indication, sponsor, prior therapy) so cross-table queries and RAG queries have real semantic overlap to exploit.
# MAGIC - **Caching:** subsequent runs skip LLM generation unless `force_regenerate = true`, keeping iteration fast.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. `site_performance` (~15,000 rows)
# MAGIC
# MAGIC Site-level operational metrics with **`trial_id`** sampled from **`trials`**.

# COMMAND ----------

N_SITES = 15_000
PART_SITES = 16

sites_spec = (
    DataGenerator(
        spark,
        name="site_performance",
        rows=N_SITES,
        partitions=PART_SITES,
        randomSeed=51,
        randomSeedMethod="fixed",
    )
    .withColumn(
        "site_seq",
        IntegerType(),
        minValue=1,
        maxValue=99_999_999,
        uniqueValues=N_SITES,
    )
    .withColumn(
        "site_id",
        StringType(),
        expr="concat('SITE-', lpad(cast(site_seq as string), 6, '0'))",
        baseColumn="site_seq",
    )
    .withColumn("trial_id", StringType(), values=trial_ids, random=True)
    .withColumn(
        "country",
        StringType(),
        values=[
            "US",
            "UK",
            "Germany",
            "France",
            "Japan",
            "Australia",
            "Canada",
            "Brazil",
            "India",
            "South Korea",
        ],
        random=True,
    )
    .withColumn(
        "screen_failure_rate",
        DoubleType(),
        minValue=0.05,
        maxValue=0.45,
        random=True,
    )
    .withColumn(
        "enrollment_rate",
        DoubleType(),
        minValue=0.5,
        maxValue=5.0,
        random=True,
    )
    .withColumn(
        "data_query_rate",
        DoubleType(),
        minValue=0.01,
        maxValue=0.15,
        random=True,
    )
    .withColumn(
        "protocol_deviation_count",
        IntegerType(),
        minValue=0,
        maxValue=25,
        random=True,
    )
)

df_sites = sites_spec.build().drop("site_seq")
df_sites.write.mode("overwrite").format("delta").option("overwriteSchema", "true").saveAsTable(
    save_tbl("site_performance")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice — `site_performance`
# MAGIC
# MAGIC - Metrics are **trial-site grain** (not patient grain): useful for **operational** dashboards and parallel worker tasks that aggregate site burden.
# MAGIC - Rates are **bounded floats** to avoid unrealistic extremes while still spanning poor vs high-performing sites.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verification

# COMMAND ----------

tables = [
    "trials",
    "patients",
    "adverse_events",
    "lab_results",
    "protocol_amendments",
    "site_performance",
]
expected = {
    "trials": N_TRIALS,
    "patients": N_PATIENTS,
    "adverse_events": N_AE,
    "lab_results": N_LABS,
    "protocol_amendments": N_AMEND,
    "site_performance": N_SITES,
}

rows = []
for t in tables:
    c = spark.table(fq(t)).count()
    rows.append((t, c, expected[t], c == expected[t]))

summary = spark.createDataFrame(
    rows, ["table_name", "row_count", "expected", "matches_expected"]
)
summary.orderBy("table_name").show(truncate=False)

display(summary.orderBy("table_name"))

# Referential spot checks
bad_ae = spark.table(fq("adverse_events")).alias("a").join(
    spark.table(fq("patients")).alias("p"),
    (F.col("a.patient_id") == F.col("p.patient_id"))
    & (F.col("a.trial_id") == F.col("p.trial_id")),
    "left_anti",
).count()
print(f"adverse_events rows failing (patient_id, trial_id) match to patients: {bad_ae}")

bad_pat = spark.table(fq("patients")).alias("p").join(
    spark.table(fq("trials")).alias("t"),
    F.col("p.trial_id") == F.col("t.trial_id"),
    "left_anti",
).count()
print(f"patients rows with trial_id not in trials: {bad_pat}")
