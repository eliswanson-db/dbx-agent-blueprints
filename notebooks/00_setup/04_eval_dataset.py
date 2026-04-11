# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — AgentBench evaluation dataset (4 tiers, configurable size)
# MAGIC
# MAGIC This notebook materializes **`{catalog}.evals.eval_dataset_v1`**: natural-language questions aligned to the synthetic **clinical_trials** schema from `00_data_generation`.
# MAGIC **Default:** 50 L1 + 50 L2 + 50 L3 + **40 L4 = 190 rows** (lighter smoke run). Set widget **L4 hybrid count** to **50** for the full **200**-question benchmark when ready.
# MAGIC
# MAGIC | Tier | Name | Skill tested |
# MAGIC |------|------|----------------|
# MAGIC | **L1** | Structured lookup | Single-table SQL; scalar or small result sets (`trials`, `patients`, `adverse_events`, `lab_results`). |
# MAGIC | **L2** | Structured analytics | Multi-table joins, aggregates, `GROUP BY` / `HAVING`, percentiles, rates across `trials`, `patients`, `adverse_events`, `lab_results`, `site_performance`, `protocol_amendments`. |
# MAGIC | **L3** | Unstructured RAG | Protocol reasoning **only** from `protocol_amendments.rationale_text` (amendment narratives: eligibility, dosing, safety, endpoints, statistics). |
# MAGIC | **L4** | Hybrid multi-hop | **Both** tabular SQL (cohorts, site metrics, safety aggregates) **and** retrieval over `rationale_text` to complete the answer. Neither SQL-only nor RAG-only suffices. |
# MAGIC
# MAGIC **Downstream:** register the Delta table as an MLflow dataset for benchmark runs (e.g. E-02).

# COMMAND ----------

# MAGIC %pip install -U -qqqq 'typing_extensions>=4.12.1' databricks-sdk mlflow

# COMMAND ----------

# Newer pydantic (pulled by mlflow 3.x) needs Sentinel from typing_extensions; DBR 16.x may ship an older copy on sys.path.
dbutils.library.restartPython()

# COMMAND ----------

import os

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("llm_endpoint", "databricks-meta-llama-3-3-70b-instruct", "LLM Endpoint")
dbutils.widgets.dropdown(
    "l4_question_count",
    os.getenv("EVAL_L4_QUESTION_COUNT", "40"),
    ["40", "50"],
    "L4 hybrid count (40=smoke, 50=full 200-Q benchmark)",
)

catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()
llm_endpoint = dbutils.widgets.get("llm_endpoint").strip()
l4_question_count = int(dbutils.widgets.get("l4_question_count").strip())

if not catalog:
    raise ValueError("catalog widget must be non-empty")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`evals`")

# No column DEFAULTs: Delta requires delta.feature.allowColumnDefaults on the table first.
spark.sql(f"""
CREATE TABLE IF NOT EXISTS `{catalog}`.`evals`.`benchmark_results` (
  approach STRING,
  tier STRING,
  scorer STRING,
  score DOUBLE,
  run_id STRING,
  latency_ms DOUBLE,
  token_count INT,
  created_at TIMESTAMP
)
USING DELTA
COMMENT 'Benchmark evaluation scores written by the AgentBench app'
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate rows, write Delta, log to MLflow
# MAGIC
# MAGIC **Two-stage generation:**
# MAGIC 1. **Deterministic scaffolding** — L1/L2 questions are template-generated with `ground_truth_sql` and `expected_facts` as the grading rubric. L3/L4 are hand-authored natural questions.
# MAGIC 2. **LLM diversification** — L1/L2 template phrasings are rephrased via `ai_query()` so questions sound like a domain expert, not a SQL template. `ground_truth_sql` and `expected_facts` are unchanged.
# MAGIC
# MAGIC New metadata: `question_style` (`direct` | `paraphrased` | `jargon` | `ambiguous`) and `original_template`.

# COMMAND ----------

from __future__ import annotations

import itertools

from pyspark.sql import Row
from pyspark.sql.types import ArrayType, StringType, StructField, StructType

import mlflow

eval_schema = StructType(
    [
        StructField("question_id", StringType()),
        StructField("question", StringType()),
        StructField("tier", StringType()),
        StructField("expected_facts", ArrayType(StringType())),
        StructField("ground_truth_sql", StringType()),
        StructField("source_tables", ArrayType(StringType())),
        StructField("difficulty_notes", StringType()),
        StructField("question_style", StringType()),
        StructField("original_template", StringType()),
    ]
)


def ct(catalog: str, schema: str) -> str:
    """Quoted three-part prefix for SQL: `catalog`.`schema`."""
    return f"`{catalog}`.`{schema}`"


def build_rows(catalog: str, schema: str, l4_limit: int = 40) -> list[dict]:
    c = ct(catalog, schema)
    rows: list[dict] = []

    def add(
        tier: str,
        qid: int,
        question: str,
        facts: list[str],
        sql: str | None,
        tables: list[str],
        notes: str,
        style: str = "direct",
    ) -> None:
        rows.append(
            {
                "question_id": f"{tier}_{qid:03d}",
                "question": question,
                "tier": tier,
                "expected_facts": facts,
                "ground_truth_sql": sql,
                "source_tables": tables,
                "difficulty_notes": notes,
                "question_style": style,
                "original_template": question,
            }
        )

    phases = ["Phase I", "Phase II", "Phase III", "Phase IV"]
    indications = ["NSCLC", "AML", "DLBCL", "CRC", "Melanoma", "Breast Cancer", "GBM"]
    statuses = ["Recruiting", "Active Not Recruiting", "Completed", "Terminated", "Withdrawn"]
    sponsors = ["Pfizer", "Roche", "Novartis", "AstraZeneca", "BMS", "MSD", "Lilly"]
    ae_terms = [
        "Neutropenia",
        "Anemia",
        "Peripheral Neuropathy",
        "Nausea",
        "Pneumonitis",
        "Hepatotoxicity",
    ]
    lab_tests = ["ALT", "AST", "Creatinine", "WBC", "Hemoglobin", "Platelet Count"]

    # ----- L1: exactly 50 single-table questions -----
    l1_i = 1

    # 14: trials — phase × indication × status
    trial_filters = list(itertools.islice(itertools.product(phases, indications, statuses), 14))
    for phase, indication, status in trial_filters:
        add(
            "L1",
            l1_i,
            f"How many {phase} trials in {indication} have status '{status}'?",
            [
                f"Filters trials.phase = '{phase}'",
                f"Filters trials.indication = '{indication}'",
                f"Filters trials.status = '{status}'",
                "Returns a single aggregate count of trials",
            ],
            f"SELECT COUNT(*) AS trial_count FROM {c}.trials "
            f"WHERE phase = '{phase}' AND indication = '{indication}' AND status = '{status}'",
            ["trials"],
            "L1: one table (`trials`), equality filters, scalar count.",
        )
        l1_i += 1

    # 8: trials — sponsor × phase
    for sp, ph in itertools.product(sponsors[:4], ["Phase III", "Phase II"]):
        add(
            "L1",
            l1_i,
            f"How many trials list sponsor '{sp}' and phase '{ph}'?",
            [
                f"Uses trials.sponsor = '{sp}'",
                f"Uses trials.phase = '{ph}'",
                "Returns COUNT(*) from trials only",
            ],
            f"SELECT COUNT(*) AS trial_count FROM {c}.trials WHERE sponsor = '{sp}' AND phase = '{ph}'",
            ["trials"],
            "L1: sponsor + phase filter on `trials`.",
        )
        l1_i += 1

    # 4: trials — aggregates / attribute filters
    add(
        "L1",
        l1_i,
        "What is the average enrollment_target across Phase III trials in NSCLC?",
        [
            "Uses trials.enrollment_target with AVG",
            "Restricts to phase Phase III and indication NSCLC",
            "Single-table aggregate",
        ],
        f"SELECT AVG(enrollment_target) AS avg_enrollment_target FROM {c}.trials "
        f"WHERE phase = 'Phase III' AND indication = 'NSCLC'",
        ["trials"],
        "L1: AVG on `trials.enrollment_target`.",
    )
    l1_i += 1
    add(
        "L1",
        l1_i,
        "What is the maximum enrollment_target among Completed CRC trials?",
        [
            "Uses MAX(trials.enrollment_target)",
            "Filters indication CRC and status Completed",
        ],
        f"SELECT MAX(enrollment_target) AS max_enrollment_target FROM {c}.trials "
        f"WHERE indication = 'CRC' AND status = 'Completed'",
        ["trials"],
        "L1: MAX aggregate on `trials`.",
    )
    l1_i += 1
    add(
        "L1",
        l1_i,
        "How many Terminated trials use primary_endpoint 'PFS'?",
        [
            "Filters trials.status = 'Terminated'",
            "Filters trials.primary_endpoint = 'PFS'",
            "Returns a count",
        ],
        f"SELECT COUNT(*) AS cnt FROM {c}.trials WHERE status = 'Terminated' AND primary_endpoint = 'PFS'",
        ["trials"],
        "L1: status + primary_endpoint on `trials`.",
    )
    l1_i += 1
    add(
        "L1",
        l1_i,
        "How many trials require prior_therapy_required = 'platinum'?",
        [
            "Filters trials.prior_therapy_required",
            "Equality match on platinum prior therapy flag",
        ],
        f"SELECT COUNT(*) AS cnt FROM {c}.trials WHERE prior_therapy_required = 'platinum'",
        ["trials"],
        "L1: categorical column on `trials`.",
    )
    l1_i += 1

    # 8: patients
    for ecog, arm in [(0, "Treatment A"), (1, "Treatment B"), (2, "Control"), (0, "Control")]:
        add(
            "L1",
            l1_i,
            f"How many patients have ecog_score = {ecog} and arm '{arm}'?",
            [
                f"Filters patients.ecog_score = {ecog}",
                f"Filters patients.arm = '{arm}'",
                "Uses patients table only",
            ],
            f"SELECT COUNT(*) AS patient_count FROM {c}.patients "
            f"WHERE ecog_score = {ecog} AND arm = '{arm}'",
            ["patients"],
            "L1: `patients` only, performance status and arm.",
        )
        l1_i += 1
    for disc in ["Adverse Event", "Disease Progression", "Withdrawal"]:
        add(
            "L1",
            l1_i,
            f"How many patients discontinued for reason '{disc}'?",
            [
                f"Filters patients.discontinuation_reason = '{disc}'",
                "COUNT on patients",
            ],
            f"SELECT COUNT(*) AS patient_count FROM {c}.patients WHERE discontinuation_reason = '{disc}'",
            ["patients"],
            "L1: discontinuation_reason on `patients`.",
        )
        l1_i += 1
    add(
        "L1",
        l1_i,
        "What is the average overall_survival_days among patients on arm 'Treatment A'?",
        [
            "Uses AVG(patients.overall_survival_days)",
            "Filters patients.arm = 'Treatment A'",
        ],
        f"SELECT AVG(overall_survival_days) AS avg_os_days FROM {c}.patients WHERE arm = 'Treatment A'",
        ["patients"],
        "L1: survival aggregate on `patients`.",
    )
    l1_i += 1

    # 8: adverse_events
    for gr in [3, 4, 5]:
        add(
            "L1",
            l1_i,
            f"How many adverse_events rows have grade = {gr}?",
            [
                f"Filters adverse_events.grade = {gr}",
                "COUNT from adverse_events only",
            ],
            f"SELECT COUNT(*) AS ae_count FROM {c}.adverse_events WHERE grade = {gr}",
            ["adverse_events"],
            "L1: CTCAE grade filter on `adverse_events`.",
        )
        l1_i += 1
    for term in ae_terms[:3]:
        add(
            "L1",
            l1_i,
            f"How many adverse_events records list ae_term '{term}'?",
            [
                f"Filters adverse_events.ae_term = '{term}'",
                "Scalar COUNT",
            ],
            f"SELECT COUNT(*) AS ae_count FROM {c}.adverse_events WHERE ae_term = '{term}'",
            ["adverse_events"],
            "L1: MedDRA-style term on `adverse_events`.",
        )
        l1_i += 1
    add(
        "L1",
        l1_i,
        "How many adverse_events led_to_discontinuation = true?",
        [
            "Filters adverse_events.led_to_discontinuation",
            "Boolean flag on AE table",
        ],
        f"SELECT COUNT(*) AS ae_count FROM {c}.adverse_events WHERE led_to_discontinuation = true",
        ["adverse_events"],
        "L1: treatment-emergent discontinuation flag.",
    )
    l1_i += 1
    add(
        "L1",
        l1_i,
        "How many adverse_events have soc = 'Blood' and relatedness = 'Related'?",
        [
            "Filters adverse_events.soc",
            "Filters adverse_events.relatedness",
        ],
        f"SELECT COUNT(*) AS ae_count FROM {c}.adverse_events WHERE soc = 'Blood' AND relatedness = 'Related'",
        ["adverse_events"],
        "L1: system organ class + causality.",
    )
    l1_i += 1

    # 8: lab_results
    for test, flg in list(itertools.product(lab_tests[:4], ["H", "L"]))[:6]:
        add(
            "L1",
            l1_i,
            f"How many lab_results rows have test_name '{test}' and flag '{flg}'?",
            [
                f"Filters lab_results.test_name = '{test}'",
                f"Filters lab_results.flag = '{flg}'",
            ],
            f"SELECT COUNT(*) AS lab_count FROM {c}.lab_results WHERE test_name = '{test}' AND flag = '{flg}'",
            ["lab_results"],
            "L1: analyte + abnormality flag on `lab_results`.",
        )
        l1_i += 1
    add(
        "L1",
        l1_i,
        "What is the average measured value for ALT labs?",
        [
            "Uses AVG(lab_results.value)",
            "Restricts lab_results.test_name = 'ALT'",
        ],
        f"SELECT AVG(value) AS avg_alt FROM {c}.lab_results WHERE test_name = 'ALT'",
        ["lab_results"],
        "L1: central lab aggregate.",
    )
    l1_i += 1
    add(
        "L1",
        l1_i,
        "How many Hemoglobin results are below reference_range_low?",
        [
            "Compares lab_results.value to lab_results.reference_range_low",
            "test_name = 'Hemoglobin'",
        ],
        f"SELECT COUNT(*) AS low_hgb_count FROM {c}.lab_results "
        f"WHERE test_name = 'Hemoglobin' AND value < reference_range_low",
        ["lab_results"],
        "L1: reference-range comparison on `lab_results`.",
    )
    l1_i += 1

    assert l1_i == 51, f"L1 expected 50 rows, got {l1_i - 1}"

    # ----- L2: exactly 50 — joins + aggregates -----
    l2_i = 1
    pairs = [
        ("NSCLC", "Phase III"),
        ("AML", "Phase II"),
        ("DLBCL", "Phase II"),
        ("CRC", "Phase III"),
        ("Melanoma", "Phase II"),
        ("Breast Cancer", "Phase III"),
        ("GBM", "Phase I"),
    ]

    for ind, ph in pairs:
        add(
            "L2",
            l2_i,
            f"What is the median overall_survival_days by patient arm for {ph} {ind} trials?",
            [
                "Joins patients to trials on trial_id",
                f"Filters trials.phase = '{ph}' and indication = '{ind}'",
                "Uses percentile_approx (median) grouped by patients.arm",
            ],
            f"SELECT p.arm, percentile_approx(p.overall_survival_days, 0.5) AS median_os_days "
            f"FROM {c}.patients p INNER JOIN {c}.trials t ON p.trial_id = t.trial_id "
            f"WHERE t.phase = '{ph}' AND t.indication = '{ind}' GROUP BY p.arm",
            ["patients", "trials"],
            "L2: two-table join, GROUP BY arm, median survival.",
        )
        l2_i += 1

    for ind, ph in pairs:
        add(
            "L2",
            l2_i,
            f"What is the median progression_free_survival_days by arm in {ph} {ind}?",
            [
                "Joins patients and trials",
                "Median of patients.progression_free_survival_days",
                "Grouped by patients.arm",
            ],
            f"SELECT p.arm, percentile_approx(p.progression_free_survival_days, 0.5) AS median_pfs_days "
            f"FROM {c}.patients p INNER JOIN {c}.trials t ON p.trial_id = t.trial_id "
            f"WHERE t.phase = '{ph}' AND t.indication = '{ind}' GROUP BY p.arm",
            ["patients", "trials"],
            "L2: join + percentile aggregate.",
        )
        l2_i += 1

    add(
        "L2",
        l2_i,
        "For each trials.sponsor, what fraction of patients have at least one Grade 3+ adverse event?",
        [
            "Joins adverse_events → patients → trials",
            "Grade 3+ means adverse_events.grade >= 3",
            "Per-sponsor rate using conditional aggregation",
        ],
        f"SELECT t.sponsor, "
        f"COUNT(DISTINCT CASE WHEN ae.grade >= 3 THEN p.patient_id END) * 1.0 / COUNT(DISTINCT p.patient_id) AS frac_g3plus "
        f"FROM {c}.trials t "
        f"INNER JOIN {c}.patients p ON p.trial_id = t.trial_id "
        f"LEFT JOIN {c}.adverse_events ae ON ae.patient_id = p.patient_id "
        f"GROUP BY t.sponsor",
        ["trials", "patients", "adverse_events"],
        "L2: three-way join, distinct patient conditioning, ratio.",
    )
    l2_i += 1

    add(
        "L2",
        l2_i,
        "Which trials.indication has the highest patient share discontinuing for 'Adverse Event'?",
        [
            "Joins patients to trials",
            "Filters patients.discontinuation_reason = 'Adverse Event'",
            "Compares rates by indication (GROUP BY trials.indication)",
        ],
        f"SELECT t.indication, COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS share_ae_disc "
        f"FROM {c}.patients p INNER JOIN {c}.trials t ON p.trial_id = t.trial_id "
        f"WHERE p.discontinuation_reason = 'Adverse Event' GROUP BY t.indication",
        ["patients", "trials"],
        "L2: discontinuation attribution by indication.",
    )
    l2_i += 1

    add(
        "L2",
        l2_i,
        "What is the average count of adverse_events per patient in Phase III trials?",
        [
            "Joins adverse_events to patients to trials",
            "Restricts trials.phase = 'Phase III'",
            "Uses COUNT grouped by patient then AVG across patients",
        ],
        f"SELECT AVG(ae_cnt) AS avg_aes_per_patient FROM ("
        f"SELECT p.patient_id, COUNT(ae.ae_id) AS ae_cnt FROM {c}.adverse_events ae "
        f"INNER JOIN {c}.patients p ON ae.patient_id = p.patient_id "
        f"INNER JOIN {c}.trials t ON p.trial_id = t.trial_id "
        f"WHERE t.phase = 'Phase III' GROUP BY p.patient_id) sub",
        ["adverse_events", "patients", "trials"],
        "L2: nested aggregation after join.",
    )
    l2_i += 1

    add(
        "L2",
        l2_i,
        "Among patients with ecog_score <= 1, what is the median Grade of Neutropenia events?",
        [
            "Joins adverse_events to patients",
            "Filters patients.ecog_score <= 1 and ae_term Neutropenia",
            "Median of adverse_events.grade",
        ],
        f"SELECT percentile_approx(ae.grade, 0.5) AS median_grade "
        f"FROM {c}.adverse_events ae INNER JOIN {c}.patients p ON ae.patient_id = p.patient_id "
        f"WHERE p.ecog_score <= 1 AND ae.ae_term = 'Neutropenia'",
        ["adverse_events", "patients"],
        "L2: patient fitness filter + AE median.",
    )
    l2_i += 1

    for country in ["Germany", "France", "UK", "US", "Japan"]:
        add(
            "L2",
            l2_i,
            f"What is the average site_performance.screen_failure_rate for sites in {country} by trials.phase?",
            [
                "Joins site_performance to trials",
                f"Filters site_performance.country = '{country}'",
                "GROUP BY trials.phase with AVG(screen_failure_rate)",
            ],
            f"SELECT t.phase, AVG(s.screen_failure_rate) AS avg_screen_fail "
            f"FROM {c}.site_performance s INNER JOIN {c}.trials t ON s.trial_id = t.trial_id "
            f"WHERE s.country = '{country}' GROUP BY t.phase",
            ["site_performance", "trials"],
            "L2: operational metrics joined to trial design.",
        )
        l2_i += 1

    add(
        "L2",
        l2_i,
        "For trials with more than 3 protocol amendments, what is the average screen_failure_rate across their sites?",
        [
            "Subquery counting protocol_amendments per trial_id",
            "HAVING COUNT(amendment_id) > 3",
            "Then AVG(site_performance.screen_failure_rate)",
        ],
        f"SELECT AVG(s.screen_failure_rate) AS avg_screen_fail "
        f"FROM {c}.site_performance s "
        f"INNER JOIN (SELECT trial_id FROM {c}.protocol_amendments GROUP BY trial_id HAVING COUNT(*) > 3) a "
        f"ON s.trial_id = a.trial_id",
        ["site_performance", "protocol_amendments"],
        "L2: amendment cardinality filter + site metric.",
    )
    l2_i += 1

    add(
        "L2",
        l2_i,
        "What is the correlation between site_performance.enrollment_rate and protocol_deviation_count?",
        [
            "Uses corr on site_performance columns",
            "Site-level analytic",
        ],
        f"SELECT corr(enrollment_rate, protocol_deviation_count) AS enroll_dev_corr FROM {c}.site_performance",
        ["site_performance"],
        "L2: bivariate correlation on site metrics.",
    )
    l2_i += 1

    add(
        "L2",
        l2_i,
        "Which trials.phase has the highest mean data_query_rate at sites?",
        [
            "Joins site_performance to trials",
            "GROUP BY phase",
            "Orders by AVG(data_query_rate)",
        ],
        f"SELECT t.phase, AVG(s.data_query_rate) AS avg_query_rate "
        f"FROM {c}.site_performance s INNER JOIN {c}.trials t ON s.trial_id = t.trial_id "
        f"GROUP BY t.phase ORDER BY avg_query_rate DESC NULLS LAST LIMIT 1",
        ["site_performance", "trials"],
        "L2: ranked group aggregate.",
    )
    l2_i += 1

    add(
        "L2",
        l2_i,
        "For NSCLC trials, what share of ALT lab_results are flagged 'H'?",
        [
            "Joins lab_results → patients → trials",
            "Restricts indication NSCLC and test_name ALT",
            "Computes proportion where lab_results.flag = 'H'",
        ],
        f"SELECT SUM(CASE WHEN l.flag = 'H' THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS frac_alt_high "
        f"FROM {c}.lab_results l "
        f"INNER JOIN {c}.patients p ON l.patient_id = p.patient_id "
        f"INNER JOIN {c}.trials t ON p.trial_id = t.trial_id "
        f"WHERE t.indication = 'NSCLC' AND l.test_name = 'ALT'",
        ["lab_results", "patients", "trials"],
        "L2: lab abnormality rate conditioned on trial indication.",
    )
    l2_i += 1

    add(
        "L2",
        l2_i,
        "What is the median Platelet Count value among patients on Treatment B in Phase II AML trials?",
        [
            "Joins lab_results, patients, trials",
            "Multiple filters: arm, phase, indication, test_name",
        ],
        f"SELECT percentile_approx(l.value, 0.5) AS median_plt "
        f"FROM {c}.lab_results l "
        f"INNER JOIN {c}.patients p ON l.patient_id = p.patient_id "
        f"INNER JOIN {c}.trials t ON p.trial_id = t.trial_id "
        f"WHERE t.phase = 'Phase II' AND t.indication = 'AML' AND p.arm = 'Treatment B' "
        f"AND l.test_name = 'Platelet Count'",
        ["lab_results", "patients", "trials"],
        "L2: three-table join + lab median.",
    )
    l2_i += 1

    add(
        "L2",
        l2_i,
        "How many protocol_amendments of type 'Safety Update' exist per trials.sponsor?",
        [
            "Joins protocol_amendments to trials",
            "Filters amendment_type = 'Safety Update'",
            "GROUP BY sponsor",
        ],
        f"SELECT t.sponsor, COUNT(*) AS safety_amend_cnt "
        f"FROM {c}.protocol_amendments pa INNER JOIN {c}.trials t ON pa.trial_id = t.trial_id "
        f"WHERE pa.amendment_type = 'Safety Update' GROUP BY t.sponsor",
        ["protocol_amendments", "trials"],
        "L2: amendment taxonomy crossed with sponsor (structured only).",
    )
    l2_i += 1

    add(
        "L2",
        l2_i,
        "What is the maximum version_number among Eligibility Criteria amendments in Phase III trials?",
        [
            "Joins protocol_amendments and trials",
            "Filters amendment_type and phase",
            "MAX(version_number)",
        ],
        f"SELECT MAX(pa.version_number) AS max_elig_version "
        f"FROM {c}.protocol_amendments pa INNER JOIN {c}.trials t ON pa.trial_id = t.trial_id "
        f"WHERE pa.amendment_type = 'Eligibility Criteria' AND t.phase = 'Phase III'",
        ["protocol_amendments", "trials"],
        "L2: amendment metadata aggregate.",
    )
    l2_i += 1

    extra_l2 = [
        (
            "For each trials.indication, how many distinct patients experienced Grade 4 Hepatotoxicity?",
            [
                "Joins adverse_events, patients, trials",
                "grade = 4 and ae_term = 'Hepatotoxicity'",
                "COUNT DISTINCT patient_id by indication",
            ],
            f"SELECT t.indication, COUNT(DISTINCT p.patient_id) AS patients_with_g4_hep "
            f"FROM {c}.adverse_events ae "
            f"INNER JOIN {c}.patients p ON ae.patient_id = p.patient_id "
            f"INNER JOIN {c}.trials t ON p.trial_id = t.trial_id "
            f"WHERE ae.grade = 4 AND ae.ae_term = 'Hepatotoxicity' GROUP BY t.indication",
            ["adverse_events", "patients", "trials"],
            "L2: hepatotoxicity burden by indication.",
        ),
        (
            "What is the average enrollment_rate for sites running Melanoma trials?",
            [
                "Joins site_performance to trials",
                "Filters trials.indication = 'Melanoma'",
                "AVG(enrollment_rate)",
            ],
            f"SELECT AVG(s.enrollment_rate) AS avg_enroll_rate "
            f"FROM {c}.site_performance s INNER JOIN {c}.trials t ON s.trial_id = t.trial_id "
            f"WHERE t.indication = 'Melanoma'",
            ["site_performance", "trials"],
            "L2: site throughput by indication.",
        ),
        (
            "Among Phase IV trials, which primary_endpoint appears most often?",
            [
                "GROUP BY trials.primary_endpoint",
                "Filter phase Phase IV",
                "Rank by COUNT(*)",
            ],
            f"SELECT primary_endpoint, COUNT(*) AS cnt FROM {c}.trials "
            f"WHERE phase = 'Phase IV' GROUP BY primary_endpoint ORDER BY cnt DESC LIMIT 1",
            ["trials"],
            "L2: mode-like aggregate.",
        ),
        (
            "What is the HAVING-filtered list of trial_id values with at least 500 patients enrolled?",
            [
                "Groups patients by trial_id",
                "HAVING COUNT(*) >= 500",
            ],
            f"SELECT p.trial_id FROM {c}.patients p GROUP BY p.trial_id HAVING COUNT(*) >= 500",
            ["patients"],
            "L2: GROUP BY + HAVING on patient counts.",
        ),
        (
            "Compare average overall_survival_days for patients with prior_lines_of_therapy >= 2 vs < 2 in NSCLC trials.",
            [
                "Joins patients to trials",
                "Case split on prior_lines_of_therapy threshold",
                "AVG(overall_survival_days) per bucket",
            ],
            f"SELECT CASE WHEN p.prior_lines_of_therapy >= 2 THEN 'ge2' ELSE 'lt2' END AS prior_bucket, "
            f"AVG(p.overall_survival_days) AS avg_os "
            f"FROM {c}.patients p INNER JOIN {c}.trials t ON p.trial_id = t.trial_id "
            f"WHERE t.indication = 'NSCLC' "
            f"GROUP BY CASE WHEN p.prior_lines_of_therapy >= 2 THEN 'ge2' ELSE 'lt2' END",
            ["patients", "trials"],
            "L2: bucketed survival comparison.",
        ),
    ]
    for q, facts, sql, tabs, note in extra_l2:
        add("L2", l2_i, q, facts, sql, tabs, note)
        l2_i += 1

    while l2_i <= 50:
        ph = phases[(l2_i - 1) % len(phases)]
        add(
            "L2",
            l2_i,
            f"For {ph} trials, what is the average patients.progression_free_survival_days among patients with ecog_score 0?",
            [
                f"Joins patients and trials; trials.phase = '{ph}'",
                "Filters patients.ecog_score = 0",
                "AVG of progression_free_survival_days",
            ],
            f"SELECT AVG(p.progression_free_survival_days) AS avg_pfs "
            f"FROM {c}.patients p INNER JOIN {c}.trials t ON p.trial_id = t.trial_id "
            f"WHERE t.phase = '{ph}' AND p.ecog_score = 0",
            ["patients", "trials"],
            "L2: join + conditional mean.",
        )
        l2_i += 1

    assert l2_i == 51

    # ----- L3: 50 — protocol amendment content (NO table/column name leaks) -----
    # Questions sound like a clinical operations expert; answers require reading amendment narratives.
    l3_data = [
        # Dose modification (10)
        ("What dose modification guidance exists for patients who develop peripheral neuropathy during treatment?",
         ["Dose hold/reduction thresholds by CTCAE grade", "Re-escalation criteria after resolution"], "direct"),
        ("How should dose holds be managed when overlapping toxicities occur with combination therapy?",
         ["References specific combination agents", "Describes sequential vs concurrent toxicity management"], "direct"),
        ("What are the recommended dose reduction steps for different grades of hepatotoxicity?",
         ["ALT/AST grade thresholds triggering each reduction level", "Monitoring intervals during hold"], "direct"),
        ("How should investigators handle dose re-escalation after a treatment interruption for hematologic toxicity?",
         ["Specifies recovery criteria (ANC, platelet thresholds)", "Timeline for re-escalation attempt"], "paraphrased"),
        ("What protocol language addresses cumulative toxicity management across multiple treatment cycles?",
         ["Discusses dose modification history tracking", "Maximum number of reductions before discontinuation"], "jargon"),
        ("What specific mg/kg or mg/m2 dose reductions are defined for neutropenia events?",
         ["References CTCAE Grade 3/4 neutropenia", "Distinct rules for febrile vs afebrile neutropenia"], "direct"),
        ("How do dose modification rules differ when patients are on monotherapy versus combination regimens?",
         ["Describes interaction-aware dose adjustments", "Notes overlapping toxicity considerations"], "paraphrased"),
        ("What guidance is provided for managing infusion reactions that require treatment interruption?",
         ["Premedication protocols for rechallenge", "Grading criteria for infusion rate modifications"], "direct"),
        ("How should dose adjustments account for patients with baseline renal impairment?",
         ["Creatinine clearance thresholds", "Modified dosing schema for renal categories"], "jargon"),
        ("What dose hold criteria are triggered by elevated bilirubin levels?",
         ["Specific bilirubin multiples of ULN", "Distinction between direct vs total bilirubin"], "direct"),
        # Eligibility (10)
        ("What are the updated eligibility requirements for patients with prior platinum-based chemotherapy?",
         ["Washout period requirements", "Line-of-therapy count restrictions"], "direct"),
        ("How have enrollment criteria changed for patients with stable brain metastases?",
         ["Asymptomatic duration requirement", "Steroid dose ceiling for CNS eligibility"], "paraphrased"),
        ("What organ function laboratory thresholds must patients meet before enrollment?",
         ["Specific ALT/AST, creatinine, and hematologic cutoffs", "Exceptions for disease-related abnormalities"], "direct"),
        ("What restrictions apply to patients with prior autoimmune conditions seeking enrollment?",
         ["Active vs controlled disease distinction", "Permitted concomitant immunosuppression levels"], "direct"),
        ("How do revised eligibility criteria address PD-L1 testing and biomarker stratification?",
         ["TPS threshold or combined positive score", "Centralized vs local testing requirements"], "jargon"),
        ("What ECOG performance status requirements have changed in recent eligibility amendments?",
         ["Previous vs revised ECOG cutoff", "Rationale from real-world performance data"], "paraphrased"),
        ("What prior therapy washout periods are currently specified for immunotherapy agents?",
         ["Half-life based calculations", "Differences by agent class (anti-PD1 vs anti-CTLA4)"], "direct"),
        ("How do the eligibility amendments address minimum and maximum age restrictions?",
         ["Pediatric vs geriatric population considerations", "Organ function age adjustments"], "direct"),
        ("What cardiac function requirements are specified for enrollment eligibility?",
         ["LVEF threshold percentages", "ECG interval criteria (QTc)"], "jargon"),
        ("What changes were made to the consent process after ethics board harmonization requests?",
         ["Multi-site consent language updates", "Regional regulatory requirements addressed"], "paraphrased"),
        # Safety monitoring (10)
        ("What monitoring protocols are in place for detecting immune-mediated pneumonitis?",
         ["Imaging schedule and clinical symptom triggers", "Corticosteroid initiation criteria"], "direct"),
        ("How should corticosteroid tapers be managed for immune-mediated adverse events?",
         ["Starting dose and taper schedule", "Criteria for infliximab or additional immunosuppression"], "direct"),
        ("What are the protocol-specified criteria for reporting suspected unexpected serious adverse reactions?",
         ["Reporting timeline requirements", "Investigator vs sponsor responsibilities"], "paraphrased"),
        ("How has the safety monitoring plan been updated based on DSMB recommendations?",
         ["Specific DSMB findings referenced", "Enhanced monitoring intervals or new safety signals"], "direct"),
        ("What protocol language addresses cardiac monitoring during treatment with targeted therapies?",
         ["ECG monitoring frequency", "Troponin or BNP thresholds triggering review"], "jargon"),
        ("How should investigators manage suspected immune-mediated colitis events?",
         ["Grading criteria and treatment algorithms", "Endoscopy recommendation thresholds"], "direct"),
        ("What enhanced monitoring requirements apply to patients experiencing endocrine immune toxicities?",
         ["Thyroid function test intervals", "Adrenal insufficiency screening protocols"], "paraphrased"),
        ("What safety amendments address the co-administration of checkpoint inhibitors and anti-angiogenic agents?",
         ["Overlapping toxicity profiles", "Additional monitoring for hypertension and proteinuria"], "direct"),
        ("How are investigators trained on updated safety reporting procedures?",
         ["Training material revisions", "Site initiation visit requirements"], "paraphrased"),
        ("What criteria determine when a patient should permanently discontinue treatment due to safety concerns?",
         ["Grade thresholds for permanent stop", "Exception criteria for selected AEs"], "direct"),
        # Endpoint/statistical (10)
        ("How has the ORR assessment methodology changed between investigator and central review?",
         ["Blinded independent central review process", "Discrepancy resolution protocol"], "direct"),
        ("What adjustments were made to the interim analysis timeline due to enrollment challenges?",
         ["Revised information fraction targets", "Impact on alpha spending function"], "paraphrased"),
        ("How was the sample size recalculated after observed event rates differed from planning assumptions?",
         ["Revised event rate estimates", "Updated power calculations"], "direct"),
        ("What changes to the statistical testing hierarchy affect interpretation of secondary endpoints?",
         ["Ordered testing procedures", "Multiplicity adjustment methodology"], "jargon"),
        ("How does the protocol address the estimand framework for intercurrent events?",
         ["Treatment policy vs hypothetical strategies", "Handling of treatment switching"], "jargon"),
        ("What patient-reported outcome measures were added as exploratory endpoints?",
         ["Specific PRO instruments (EORTC QLQ, EQ-5D)", "Assessment schedule and missing data handling"], "direct"),
        ("How do the alpha spending function adjustments preserve overall Type I error control?",
         ["Spending function type (O'Brien-Fleming, Lan-DeMets)", "Boundary crossing rules"], "jargon"),
        ("What sensitivity analyses were added to assess robustness of the primary analysis?",
         ["Per-protocol vs ITT differences", "Missing data imputation strategies"], "direct"),
        ("How has the approach to subgroup analysis planning evolved across protocol versions?",
         ["Pre-specified vs exploratory subgroups", "Interaction testing methodology"], "paraphrased"),
        ("What futility stopping boundaries are defined for the interim analysis?",
         ["Conditional power thresholds", "DSMB recommendation process for early stopping"], "direct"),
        # Administrative/operational (10)
        ("What CRO and vendor transitions have been documented in protocol amendments?",
         ["Central lab vendor changes", "IVRS/IWRS platform migration details"], "direct"),
        ("How have investigational product supply chain logistics been updated?",
         ["Distribution network changes", "Temperature excursion handling updates"], "paraphrased"),
        ("What data management platform migrations are described in recent amendments?",
         ["EDC system transition timelines", "Data integrity verification procedures"], "direct"),
        ("How have principal investigator changes been handled across trial sites?",
         ["Regulatory notification requirements", "Qualification review process"], "paraphrased"),
        ("What audit-readiness documentation requirements were introduced?",
         ["Essential document maintenance standards", "TMF completeness benchmarks"], "direct"),
        ("What regulatory submission timeline updates are reflected in the amendment history?",
         ["Filing date adjustments by region", "Rolling submission strategy changes"], "direct"),
        ("How do amendments address multi-country coordination challenges for global trials?",
         ["Country-specific protocol addenda", "Ethics committee harmonization approach"], "paraphrased"),
        ("What changes to the data monitoring committee charter have been documented?",
         ["Meeting frequency updates", "Unblinding procedure modifications"], "direct"),
        ("How have patient recruitment strategy amendments addressed underperforming sites?",
         ["Site activation/deactivation criteria", "Rescue enrollment strategies"], "paraphrased"),
        ("What protocol amendment rationale addresses the balance between enrollment speed and data quality?",
         ["Competing priorities framework", "Site capability assessment updates"], "ambiguous"),
    ]
    for i, (q, facts, style) in enumerate(l3_data, 1):
        add("L3", i, q, facts, None, ["protocol_amendments"],
            "L3: requires retrieval over amendment narratives; question does not name database tables.", style)

    assert len([r for r in rows if r["tier"] == "L3"]) == 50

    # ----- L4: 50 — hybrid multi-hop (SQL + RAG, natural phrasing) -----
    # Each question requires: (a) figuring out which tables to query, (b) what joins to use,
    # (c) which protocol sections to retrieve. Neither SQL-only nor RAG-only suffices.
    l4_data = [
        # Site performance + amendments (10)
        ("Which European trial sites are struggling with patient screening, and what protocol changes have been proposed to address enrollment barriers?",
         ["SQL: site_performance filtered by EU countries + high screen_failure_rate",
          "RAG: eligibility amendment rationale on enrollment barriers",
          "Must connect site metrics to documented protocol responses"],
         ["site_performance", "trials", "protocol_amendments"], "paraphrased"),
        ("For trials with the highest site-level protocol deviations, what operational amendments have been implemented to improve compliance?",
         ["SQL: site_performance ranked by protocol_deviation_count",
          "RAG: administrative amendment rationale on compliance improvements",
          "Ties deviation rates to specific amendment responses"],
         ["site_performance", "trials", "protocol_amendments"], "direct"),
        ("How do screen failure rates at Japanese trial sites compare to US sites, and what eligibility modifications address regional screening differences?",
         ["SQL: site_performance.screen_failure_rate grouped by country for Japan vs US",
          "RAG: eligibility amendment rationale referencing regional differences",
          "Quantitative comparison linked to qualitative rationale"],
         ["site_performance", "trials", "protocol_amendments"], "direct"),
        ("What is the average enrollment rate at sites running Melanoma trials, and what recruitment strategy changes are documented in amendments?",
         ["SQL: site_performance.enrollment_rate joined to trials filtered by indication",
          "RAG: administrative or eligibility amendment rationale on recruitment",
          "Must present both the metric and the documented response"],
         ["site_performance", "trials", "protocol_amendments"], "paraphrased"),
        ("For trials where data query rates exceed the portfolio average, what data management improvements have been documented?",
         ["SQL: site_performance.data_query_rate above average threshold",
          "RAG: administrative amendment rationale on data management",
          "Links data quality metrics to operational amendments"],
         ["site_performance", "trials", "protocol_amendments"], "direct"),
        ("Which sponsors have sites with the worst enrollment-to-screening ratios, and what eligibility simplifications have they implemented?",
         ["SQL: sponsor-level aggregation of site_performance metrics",
          "RAG: eligibility amendment rationale by sponsor's trials",
          "Connects sponsor-level operational metrics to protocol changes"],
         ["site_performance", "trials", "protocol_amendments"], "ambiguous"),
        ("How do German site enrollment rates for Phase III trials compare to the global average, and what amendments address country-specific regulatory requirements?",
         ["SQL: site_performance for Germany vs global, joined to trials on phase",
          "RAG: amendment rationale on regional regulatory differences",
          "Quantitative comparison plus regulatory narrative"],
         ["site_performance", "trials", "protocol_amendments"], "direct"),
        ("For trials with more than 5 protocol amendments, how do their site performance metrics compare to less-amended trials?",
         ["SQL: amendment count per trial joined to site_performance aggregates",
          "RAG: amendment rationale explaining the need for multiple revisions",
          "Connects amendment burden to operational outcomes"],
         ["site_performance", "protocol_amendments", "trials"], "paraphrased"),
        ("What is the relationship between site protocol deviation counts and the presence of safety-related amendments?",
         ["SQL: deviation counts from site_performance linked to safety amendment counts",
          "RAG: safety amendment rationale discussing protocol adherence",
          "Statistical relationship plus narrative explanation"],
         ["site_performance", "protocol_amendments", "trials"], "jargon"),
        ("Which trials have the widest enrollment rate variance across sites, and what operational amendments address site-level performance disparities?",
         ["SQL: variance of site_performance.enrollment_rate by trial_id",
          "RAG: administrative amendment rationale on site management",
          "Identifies high-variance trials and their documented responses"],
         ["site_performance", "trials", "protocol_amendments"], "direct"),
        # AE profiles + amendments (10)
        ("Which sponsors have the highest rates of severe adverse events, and what safety protocol changes have they implemented?",
         ["SQL: Grade 3+ AE rates per sponsor via adverse_events, patients, trials joins",
          "RAG: safety amendment rationale for high-AE-burden sponsors",
          "Must quantify rates AND summarize documented safety responses"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "direct"),
        ("Among NSCLC trials, which have the worst hematologic toxicity profiles, and what dose modification rationale explains the current approach?",
         ["SQL: hematologic AE counts per trial for NSCLC indication",
          "RAG: dose modification rationale for hematologic toxicity management",
          "Trial-level toxicity ranking plus narrative dosing rationale"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "paraphrased"),
        ("Which indications have the highest discontinuation rates due to adverse events, and what safety monitoring enhancements have been documented?",
         ["SQL: discontinuation rates by indication from patients joined to trials",
          "RAG: safety amendment rationale on monitoring enhancements",
          "Indication-level discontinuation metrics plus safety narrative"],
         ["patients", "trials", "protocol_amendments"], "direct"),
        ("For Phase III trials with high rates of Grade 4 hepatotoxicity, what liver function monitoring changes are described in their amendments?",
         ["SQL: Grade 4 hepatotoxicity counts per Phase III trial from adverse_events",
          "RAG: safety or dose modification rationale on LFT monitoring intervals",
          "Identifies affected trials and their documented monitoring responses"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "direct"),
        ("How do adverse event profiles differ between treatment arms in Breast Cancer trials, and what do dose modification amendments recommend?",
         ["SQL: AE rates by arm for Breast Cancer trials via patients/adverse_events joins",
          "RAG: dose modification amendment rationale for Breast Cancer",
          "Arm-level comparison plus dosing narrative"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "paraphrased"),
        ("Among patients discontinuing for adverse events in Phase III trials, which AE terms are most common, and what dose guidance exists for those events?",
         ["SQL: top AE terms from adverse_events where led_to_discontinuation is true, Phase III only",
          "RAG: dose modification rationale for the identified leading AE terms",
          "Identifies top discontinuation drivers and their dosing protocols"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "direct"),
        ("How does the rate of immune-mediated adverse events compare across sponsors, and what corticosteroid management protocols have been specified?",
         ["SQL: immune-related AE rates by sponsor (soc-based or term-based filtering)",
          "RAG: safety amendment rationale on corticosteroid management",
          "Sponsor-level comparison plus steroid protocol details"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "direct"),
        ("For AML trials, which specific adverse events led to the most dose modifications, and how do amendments describe the dose adjustment rationale?",
         ["SQL: AE terms with action_taken = Dose Reduced/Delayed for AML trials",
          "RAG: dose modification amendment rationale for AML-specific toxicities",
          "Identifies AE-driven modifications and their protocol justification"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "paraphrased"),
        ("Which trials have the highest proportion of patients experiencing febrile neutropenia, and what enhanced monitoring protocols have been added?",
         ["SQL: febrile neutropenia rates per trial from adverse_events",
          "RAG: safety amendment rationale on neutropenia monitoring",
          "Rates plus documented monitoring enhancements"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "direct"),
        ("Among trials requiring prior anti-PD1 therapy, how do rechallenge-related AE patterns compare, and what do eligibility amendments say about rechallenge criteria?",
         ["SQL: AE profiles for anti-PD1 prior therapy trials from patients/adverse_events/trials",
          "RAG: eligibility amendment rationale on rechallenge or re-exposure criteria",
          "AE data plus eligibility narrative on prior immunotherapy"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "jargon"),
        # Survival/labs + amendments (10)
        ("For trials with the longest median overall survival, what do their protocol amendments reveal about dose modification strategies?",
         ["SQL: median OS by trial from patients, ranking by survival",
          "RAG: dose modification rationale for top-performing trials",
          "Connects survival outcomes to dosing protocol narrative"],
         ["patients", "trials", "protocol_amendments"], "paraphrased"),
        ("How do patients with high prior lines of therapy compare in survival outcomes, and what eligibility relaxations have been documented for heavily pretreated patients?",
         ["SQL: survival comparison by prior_lines_of_therapy bucket from patients",
          "RAG: eligibility amendment rationale on prior therapy requirements",
          "Survival data stratified by treatment history plus eligibility narrative"],
         ["patients", "trials", "protocol_amendments"], "direct"),
        ("What is the average lab abnormality rate for liver function tests across Phase III trials, and how do amendments address hepatotoxicity monitoring thresholds?",
         ["SQL: lab_results flag rates for ALT/AST in Phase III trials",
          "RAG: safety or dose modification rationale on hepatotoxicity monitoring",
          "Lab abnormality rates plus monitoring protocol details"],
         ["lab_results", "patients", "trials", "protocol_amendments"], "direct"),
        ("Among Phase II Melanoma trials, what is the median PFS by arm, and how do endpoint amendments explain the choice of primary endpoint?",
         ["SQL: median PFS by arm for Phase II Melanoma from patients/trials",
          "RAG: endpoint change amendment rationale on primary endpoint selection",
          "Arm-level PFS data plus endpoint rationale"],
         ["patients", "trials", "protocol_amendments"], "direct"),
        ("How do Platelet Count trends differ between treatment arms in AML trials, and what dose hold criteria are specified for thrombocytopenia?",
         ["SQL: platelet count distributions by arm for AML from lab_results/patients/trials",
          "RAG: dose modification rationale on thrombocytopenia management",
          "Lab data comparison plus dosing protocol for low platelets"],
         ["lab_results", "patients", "trials", "protocol_amendments"], "paraphrased"),
        ("How do WBC values in Phase I trials compare to Phase III trials, and what monitoring frequency differences are specified in safety amendments?",
         ["SQL: WBC lab_results distributions by trial phase",
          "RAG: safety amendment rationale on monitoring schedules by phase",
          "Phase-level lab comparison plus monitoring frequency narrative"],
         ["lab_results", "patients", "trials", "protocol_amendments"], "direct"),
        ("For patients with ECOG 0-1 in CRC trials, what is the median overall survival, and what do statistical plan amendments say about the expected treatment effect?",
         ["SQL: median OS for ECOG 0-1 CRC patients from patients/trials",
          "RAG: statistical plan rationale on expected effect sizes",
          "Survival data plus statistical planning narrative"],
         ["patients", "trials", "protocol_amendments"], "direct"),
        ("Which trials show the largest survival difference between treatment arms, and how do statistical plan amendments address the observed effect sizes?",
         ["SQL: per-trial arm-level survival differences from patients",
          "RAG: statistical plan rationale discussing effect size assumptions",
          "Quantified arm differences plus statistical narrative"],
         ["patients", "trials", "protocol_amendments"], "paraphrased"),
        ("For trials requiring prior taxane therapy, how do peripheral neuropathy rates compare, and what dose modification amendments address this known risk?",
         ["SQL: peripheral neuropathy AE rates for prior-taxane trials",
          "RAG: dose modification rationale specifically for neuropathy management",
          "Neuropathy rates plus documented dose adjustment protocols"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "direct"),
        ("What is the relationship between patient enrollment patterns and the timing of eligibility amendments?",
         ["SQL: enrollment_date distributions and amendment_date patterns per trial",
          "RAG: eligibility amendment rationale discussing enrollment challenges",
          "Temporal analysis plus narrative on enrollment-driven changes"],
         ["patients", "protocol_amendments", "trials"], "ambiguous"),
        # Cross-cutting / complex (10)
        ("How do trials with biomarker stratification differ in severe toxicity rates compared to unstratified trials, and what do eligibility amendments say about testing?",
         ["SQL: Grade 3+ AE rates stratified by trials.has_biomarker_stratification",
          "RAG: eligibility amendment rationale on biomarker testing requirements",
          "Stratification-level toxicity comparison plus biomarker narrative"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "direct"),
        ("Among trials that terminated early, what safety signals are reflected in both the adverse event data and the documented amendment rationale?",
         ["SQL: AE profiles for terminated trials from patients/adverse_events/trials",
          "RAG: safety amendment rationale for terminated trials",
          "Connects observed safety data to documented safety concerns"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "paraphrased"),
        ("Which Phase III sponsors have the most eligibility amendments, and what demographic or biomarker changes drove those revisions?",
         ["SQL: amendment counts by sponsor for Phase III eligibility amendments",
          "RAG: eligibility amendment rationale on what changed and why",
          "Amendment frequency data plus revision justification"],
         ["protocol_amendments", "trials"], "direct"),
        ("For trials where patients have the highest rates of dose reductions due to adverse events, what do the protocol amendments say about balancing efficacy and safety?",
         ["SQL: dose reduction rates per trial from adverse_events.action_taken",
          "RAG: dose modification or safety rationale on risk-benefit balance",
          "Dose modification rates plus risk-benefit narrative"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "paraphrased"),
        ("How does the choice of primary endpoint correlate with trial phase and indication, and what do endpoint amendment rationales cite as driving evidence?",
         ["SQL: primary_endpoint distribution by phase and indication from trials",
          "RAG: endpoint change rationale discussing evidence basis",
          "Endpoint distribution analysis plus evidence narrative"],
         ["trials", "protocol_amendments"], "jargon"),
        ("For oncology trials that started before 2020 versus after, how do their amendment patterns differ, and what does this suggest about evolving regulatory expectations?",
         ["SQL: amendment counts and types by trial start_year cohort",
          "RAG: amendment rationale mentioning regulatory guidance or evolving standards",
          "Temporal amendment pattern analysis plus regulatory context"],
         ["trials", "protocol_amendments"], "ambiguous"),
        ("Which DLBCL trials have the highest Grade 3+ AE rates per patient, and what safety monitoring and dose modification protocols are documented?",
         ["SQL: per-trial Grade 3+ AE intensity for DLBCL indication",
          "RAG: safety and dose modification rationale for DLBCL trials",
          "Trial-level toxicity intensity plus combined safety/dosing narrative"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "direct"),
        ("For trials with both high enrollment rates and high screen failure rates, what do eligibility amendments reveal about the tension between access and quality?",
         ["SQL: site_performance identifying trials with both high enrollment and screening failure",
          "RAG: eligibility amendment rationale discussing access vs quality tradeoffs",
          "Identifies paradox trials and explains documented resolution approaches"],
         ["site_performance", "trials", "protocol_amendments"], "paraphrased"),
        ("How do Roche-sponsored CRC trials compare to Novartis-sponsored CRC trials in terms of Grade 4 AE rates, and what safety amendments reflect these differences?",
         ["SQL: Grade 4 AE rates for CRC trials by sponsor from adverse_events/patients/trials",
          "RAG: safety amendment rationale for Roche vs Novartis CRC programs",
          "Head-to-head safety comparison plus sponsor-specific safety narrative"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "direct"),
        ("For Phase IV trials with safety-related amendments, how do their real-world adverse event rates compare to earlier-phase trials in the same indication?",
         ["SQL: AE rates for Phase IV vs earlier phases by indication",
          "RAG: safety amendment rationale in Phase IV context",
          "Cross-phase safety comparison plus post-marketing safety narrative"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "paraphrased"),
        # Additional hybrid (10) — default slice uses first 40 L4; set l4_question_count=50 for full 200-Q set
        ("Which trial sites in Canada show elevated protocol deviations, and what Canadian regulatory amendments reference those sites?",
         ["SQL: site_performance filtered by country with deviation metrics",
          "RAG: administrative amendment rationale for Canadian regulatory context",
          "Site-level SQL plus jurisdiction-specific amendment text"],
         ["site_performance", "trials", "protocol_amendments"], "direct"),
        ("What is the correlation between mean lab_result abnormality rates and amendment frequency per trial?",
         ["SQL: join lab_results aggregates to protocol_amendments counts per trial",
          "RAG: amendment rationale when labs triggered protocol updates",
          "Correlation framing requires both structured metrics and narrative"],
         ["lab_results", "patients", "trials", "protocol_amendments"], "jargon"),
        ("For GBM trials specifically, how do PFS outcomes relate to documented safety amendments about CNS monitoring?",
         ["SQL: patients/trials filtered to GBM indication with PFS metrics",
          "RAG: safety amendments on CNS imaging or neurological monitoring",
          "Indication-specific survival plus CNS safety narrative"],
         ["patients", "trials", "protocol_amendments"], "paraphrased"),
        ("Which trials combine high screen failure with low enrollment rate, and what eligibility amendments were written to widen inclusion?",
         ["SQL: site_performance metrics identifying poor-recruiting trials",
          "RAG: eligibility amendment text broadening inclusion criteria",
          "Operational SQL plus inclusion-criteria narrative"],
         ["site_performance", "trials", "protocol_amendments"], "direct"),
        ("How do Grade 3+ infection-related AEs cluster by trial phase, and what infectious-disease amendments updated prophylaxis rules?",
         ["SQL: adverse_events filtered to infection SOC or terms by phase",
          "RAG: safety amendments on antimicrobial prophylaxis",
          "AE stratification plus prophylaxis protocol changes"],
         ["adverse_events", "patients", "trials", "protocol_amendments"], "direct"),
        ("Among patients with elevated creatinine at baseline, how does OS compare to those without, and what renal eligibility amendments apply?",
         ["SQL: lab_results creatinine join patients survival stratified by baseline renal function",
          "RAG: eligibility amendments on creatinine clearance cutoffs",
          "Lab-based cohort SQL plus renal eligibility narrative"],
         ["lab_results", "patients", "trials", "protocol_amendments"], "paraphrased"),
        ("What fraction of protocol amendments are 'Safety Update' type per sponsor, and how do those sponsors' AE severity profiles differ?",
         ["SQL: protocol_amendments counts by type and sponsor joined to AE aggregates",
          "RAG: safety update amendment rationale text",
          "Structured amendment taxonomy plus sponsor AE comparison"],
         ["protocol_amendments", "trials", "adverse_events", "patients"], "ambiguous"),
        ("For trials using biomarker stratification, what is the difference in median PFS between strata, and what endpoint amendments discuss biomarker-driven analyses?",
         ["SQL: patients/trials with has_biomarker_stratification and PFS by stratum",
          "RAG: endpoint amendments on biomarker subgroup reporting",
          "Subgroup survival SQL plus statistical analysis narrative"],
         ["patients", "trials", "protocol_amendments"], "direct"),
        ("Which site countries have the highest median data_query_rate, and what data-management amendments describe query reduction initiatives?",
         ["SQL: site_performance grouped by country with median data_query_rate",
          "RAG: administrative amendments on data quality or query management",
          "Country-level operational metric plus DM initiative narrative"],
         ["site_performance", "trials", "protocol_amendments"], "paraphrased"),
        ("How do amendment version_numbers accumulate over calendar time for long-running trials, and what do later amendments say about cumulative protocol drift?",
         ["SQL: protocol_amendments version_number and dates by trial over time",
          "RAG: amendment rationale referencing cumulative changes or drift control",
          "Temporal SQL on amendments plus drift narrative"],
         ["protocol_amendments", "trials"], "jargon"),
    ]
    if l4_limit not in (40, 50):
        raise ValueError(f"l4_limit must be 40 or 50, got {l4_limit}")
    if len(l4_data) < l4_limit:
        raise ValueError(f"l4_data has {len(l4_data)} rows; need at least {l4_limit}")
    l4_use = l4_data[:l4_limit]
    for i, (q, facts, tables, style) in enumerate(l4_use, 1):
        add("L4", i, q, facts, None, tables,
            "L4 hybrid: requires SQL for cohort identification and RAG for amendment narrative; neither alone suffices.", style)

    assert len([r for r in rows if r["tier"] == "L4"]) == l4_limit
    assert len(rows) == 150 + l4_limit
    return rows


rows = build_rows(catalog, schema, l4_limit=l4_question_count)
df = spark.createDataFrame([Row(**r) for r in rows], schema=eval_schema)

# COMMAND ----------

# MAGIC %md
# MAGIC ### LLM diversification of L1/L2 question phrasings
# MAGIC
# MAGIC Template questions are rephrased via `ai_query()` to sound like a domain expert.
# MAGIC `ground_truth_sql`, `expected_facts`, and `source_tables` are unchanged.

# COMMAND ----------

from pyspark.sql import functions as F

# Only rephrase L1/L2 (L3/L4 are already natural)
df_l12 = df.filter(F.col("tier").isin("L1", "L2"))
df_l34 = df.filter(F.col("tier").isin("L3", "L4"))

print(f"Diversifying {df_l12.count()} L1/L2 questions via ai_query('{llm_endpoint}')...")
df_l12 = (
    df_l12
    .withColumn(
        "_prompt",
        F.concat(
            F.lit(
                "Rephrase this clinical trial database question in natural language as a domain "
                "expert would ask it. Vary phrasing, use abbreviations or synonyms where natural. "
                "Keep the semantic meaning identical. Return ONLY the rephrased question.\n\n"
                "Original: "
            ),
            F.col("question"),
        ),
    )
    .withColumn("question", F.expr(f"ai_query('{llm_endpoint}', _prompt)"))
    .drop("_prompt")
)

df = df_l12.unionByName(df_l34)

out_tbl = f"{catalog}.evals.eval_dataset_v1"
df.write.mode("overwrite").format("delta").option("overwriteSchema", "true").saveAsTable(out_tbl)

print(f"Wrote {df.count()} rows to {out_tbl}")

# COMMAND ----------

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(f"/Shared/{catalog}_agentbench_datasets")

with mlflow.start_run(run_name="eval_dataset_v1_register"):
    mlflow.log_input(
        mlflow.data.from_spark(
            df,
            table_name=f"{catalog}.evals.eval_dataset_v1",
            name="agentbench_eval_v1",
        )
    )

print("Logged MLflow dataset input on run 'eval_dataset_v1_register'.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary — counts and examples

# COMMAND ----------

from pyspark.sql import functions as F

summary_counts = df.groupBy("tier").count().orderBy("tier")
display(summary_counts)

print("\nExample questions (3 per tier):\n")
for tier in ["L1", "L2", "L3", "L4"]:
    print(f"--- {tier} ---")
    for row in df.filter(F.col("tier") == tier).select("question_id", "question").limit(3).collect():
        print(f"  [{row.question_id}] {row.question}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice
# MAGIC
# MAGIC - **L1/L2 diversity**: template questions are LLM-rephrased so no two runs produce identical phrasings, yet `ground_truth_sql` remains the grading rubric.
# MAGIC - **L3 naturalness**: questions never reference database tables or columns — they sound like clinical operations experts asking about protocol content.
# MAGIC - **L4 multi-hop**: every question requires figuring out *which* tables to query, *which* joins to use, *and* which protocol sections to retrieve. Neither SQL-only nor RAG-only suffices.
# MAGIC - **`question_style`** metadata enables R-08's crossover analysis (plan-first vs. retrieve-first on `direct` vs. `ambiguous` phrasings).
