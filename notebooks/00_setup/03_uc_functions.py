# Databricks notebook source
# MAGIC %md
# MAGIC # Unity Catalog Python UDFs for agent tool selection
# MAGIC
# MAGIC This notebook registers **eight** Unity Catalog **Python** scalar functions in `{catalog}.{schema}`.
# MAGIC Those functions are exposed to agents as **tools**: the SQL **`COMMENT`** on each function (mirrored from the Python **docstring** in the DDL) is what the LLM typically sees when choosing which tool to call.
# MAGIC
# MAGIC Run **`00_data_generation`** first so the underlying Delta tables exist.

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk

# COMMAND ----------

dbutils.widgets.text("catalog", "eswanson_demo", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")

catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()

if not catalog or not schema:
    raise ValueError("catalog and schema widgets must be non-empty")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register Python UDFs
# MAGIC
# MAGIC Each function uses `LANGUAGE PYTHON`, runs `spark.sql(...)` inside the body, and returns **`json.dumps(...)`** so the catalog type stays **`STRING`**.

# COMMAND ----------

def _fq(c: str, s: str, t: str) -> str:
    return f"`{c}`.`{s}`.`{t}`"


pat = _fq(catalog, schema, "patients")
tri = _fq(catalog, schema, "trials")
ae = _fq(catalog, schema, "adverse_events")
lab = _fq(catalog, schema, "lab_results")
site = _fq(catalog, schema, "site_performance")
amend = _fq(catalog, schema, "protocol_amendments")

# 1 — get_ae_summary
spark.sql(
    f"""
CREATE OR REPLACE FUNCTION `{catalog}`.`{schema}`.`get_ae_summary`(trial_id STRING, grade_threshold INT)
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Returns a JSON summary of adverse events for a given trial filtered by minimum grade. Includes total patient count, affected patient count, rate, and breakdown by System Organ Class.'
AS $$
from pyspark.sql import SparkSession
import json

def get_ae_summary(trial_id, grade_threshold):
    spark = SparkSession.builder.getOrCreate()
    _pat = {pat!r}
    _ae = {ae!r}
    tid = str(trial_id).replace("'", "''")
    gt = int(grade_threshold)
    tot_df = spark.sql(
        "SELECT COUNT(DISTINCT patient_id) AS total_patients FROM "
        + _pat
        + " WHERE trial_id = '"
        + tid
        + "'"
    )
    total = int(tot_df.collect()[0]["total_patients"] or 0)
    ae_df = spark.sql(
        "SELECT COUNT(DISTINCT patient_id) AS ae_patients FROM "
        + _ae
        + " WHERE trial_id = '"
        + tid
        + "' AND grade >= "
        + str(gt)
    )
    ae_patients = int(ae_df.collect()[0]["ae_patients"] or 0)
    soc_df = spark.sql(
        "SELECT soc, COUNT(DISTINCT patient_id) AS patients_in_soc FROM "
        + _ae
        + " WHERE trial_id = '"
        + tid
        + "' AND grade >= "
        + str(gt)
        + " GROUP BY soc ORDER BY patients_in_soc DESC"
    )
    soc_breakdown = [r.asDict() for r in soc_df.collect()]
    rate = (ae_patients / total) if total else None
    out = {{
        "trial_id": trial_id,
        "total_patients": total,
        "ae_patients": ae_patients,
        "soc_breakdown": soc_breakdown,
        "rate": rate,
    }}
    return json.dumps(out)
$$
"""
)

# 2 — get_patient_cohort
spark.sql(
    f"""
CREATE OR REPLACE FUNCTION `{catalog}`.`{schema}`.`get_patient_cohort`(indication STRING, phase STRING, ecog_max INT, prior_therapy STRING)
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Returns patient IDs for a cohort matching the specified indication, trial phase, maximum ECOG score, and prior therapy requirement. Use for downstream analysis of specific patient populations.'
AS $$
from pyspark.sql import SparkSession
import json

def get_patient_cohort(indication, phase, ecog_max, prior_therapy):
    spark = SparkSession.builder.getOrCreate()
    _pat = {pat!r}
    _tri = {tri!r}
    ind = str(indication).replace("'", "''")
    ph = str(phase).replace("'", "''")
    em = int(ecog_max)
    pt = str(prior_therapy).replace("'", "''")
    sql = (
        "SELECT p.patient_id FROM "
        + _pat
        + " p JOIN "
        + _tri
        + " t ON p.trial_id = t.trial_id WHERE t.indication = '"
        + ind
        + "' AND t.phase = '"
        + ph
        + "' AND p.ecog_score <= "
        + str(em)
        + " AND t.prior_therapy_required = '"
        + pt
        + "'"
    )
    rows = [r["patient_id"] for r in spark.sql(sql).collect()]
    return json.dumps(rows)
$$
"""
)

# 3 — get_lab_trends
spark.sql(
    f"""
CREATE OR REPLACE FUNCTION `{catalog}`.`{schema}`.`get_lab_trends`(patient_id STRING, test_name STRING, visit_start INT, visit_end INT)
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Returns time-series lab results for a specific patient and test within a visit day range. Output is a JSON array sorted by visit_day with value, unit, and flag (H/L/N) per measurement.'
AS $$
from pyspark.sql import SparkSession
import json

def get_lab_trends(patient_id, test_name, visit_start, visit_end):
    spark = SparkSession.builder.getOrCreate()
    _lab = {lab!r}
    pid = str(patient_id).replace("'", "''")
    tn = str(test_name).replace("'", "''")
    vs = int(visit_start)
    ve = int(visit_end)
    sql = (
        "SELECT visit_day, value, unit, flag FROM "
        + _lab
        + " WHERE patient_id = '"
        + pid
        + "' AND test_name = '"
        + tn
        + "' AND visit_day BETWEEN "
        + str(vs)
        + " AND "
        + str(ve)
        + " ORDER BY visit_day"
    )
    series = [r.asDict() for r in spark.sql(sql).collect()]
    for r in series:
        if r.get("value") is not None:
            r["value"] = float(r["value"])
    return json.dumps(series)
$$
"""
)

# 4 — get_site_performance
spark.sql(
    f"""
CREATE OR REPLACE FUNCTION `{catalog}`.`{schema}`.`get_site_performance`(trial_id STRING, metric STRING)
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Returns sites ranked by the specified performance metric for a trial. Valid metrics: screen_failure_rate, enrollment_rate, data_query_rate, protocol_deviation_count. Output is JSON array of {{site_id, country, metric_value}} sorted descending.'
AS $$
from pyspark.sql import SparkSession
import json

def get_site_performance(trial_id, metric):
    spark = SparkSession.builder.getOrCreate()
    _site = {site!r}
    tid = str(trial_id).replace("'", "''")
    m = str(metric).strip().lower()
    col = {{
        "screen_failure_rate": "screen_failure_rate",
        "enrollment_rate": "enrollment_rate",
        "data_query_rate": "data_query_rate",
        "protocol_deviation_count": "protocol_deviation_count",
    }}.get(m)
    if col is None:
        return json.dumps({{
            "error": "invalid_metric",
            "metric": metric,
            "allowed": ["screen_failure_rate", "enrollment_rate", "data_query_rate", "protocol_deviation_count"],
        }})
    sql = (
        "SELECT site_id, country, "
        + col
        + " AS metric_value FROM "
        + _site
        + " WHERE trial_id = '"
        + tid
        + "' ORDER BY metric_value DESC"
    )
    rows = [r.asDict() for r in spark.sql(sql).collect()]
    for r in rows:
        mv = r.get("metric_value")
        if mv is not None and col != "protocol_deviation_count":
            r["metric_value"] = float(mv)
        elif mv is not None:
            r["metric_value"] = int(mv)
    return json.dumps(rows)
$$
"""
)

# 5 — search_protocol_amendments
spark.sql(
    f"""
CREATE OR REPLACE FUNCTION `{catalog}`.`{schema}`.`search_protocol_amendments`(trial_id STRING, keyword STRING)
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Searches protocol amendment rationale text for a given trial and keyword. Returns matching amendment excerpts with amendment_type and version_number. Useful for finding dose modification rules, eligibility changes, or safety updates.'
AS $$
from pyspark.sql import SparkSession
import json

def search_protocol_amendments(trial_id, keyword):
    spark = SparkSession.builder.getOrCreate()
    _amend = {amend!r}
    tid = str(trial_id).replace("'", "''")
    needle = str(keyword).replace("'", "''")
    df = spark.sql(
        "SELECT amendment_type, version_number, rationale_text FROM "
        + _amend
        + " WHERE trial_id = '"
        + tid
        + "' AND locate(lower('"
        + needle
        + "'), lower(rationale_text)) > 0"
    )
    hits = []
    for r in df.collect():
        text = r["rationale_text"] or ""
        excerpt = text[:400] + ("..." if len(text) > 400 else "")
        hits.append({{
            "amendment_type": r["amendment_type"],
            "version_number": int(r["version_number"]),
            "excerpt": excerpt,
        }})
    return json.dumps(hits)
$$
"""
)

# 6 — get_survival_stats
spark.sql(
    f"""
CREATE OR REPLACE FUNCTION `{catalog}`.`{schema}`.`get_survival_stats`(indication STRING, phase STRING, arm STRING)
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Computes median overall survival and progression-free survival days for patients matching the specified indication, phase, and arm. Returns JSON with median_os_days, median_pfs_days, and patient_count.'
AS $$
from pyspark.sql import SparkSession
import json

def get_survival_stats(indication, phase, arm):
    spark = SparkSession.builder.getOrCreate()
    _pat = {pat!r}
    _tri = {tri!r}
    ind = str(indication).replace("'", "''")
    ph = str(phase).replace("'", "''")
    ar = str(arm).replace("'", "''")
    sql = (
        "SELECT PERCENTILE_APPROX(p.overall_survival_days, 0.5) AS median_os_days, "
        "PERCENTILE_APPROX(p.progression_free_survival_days, 0.5) AS median_pfs_days, "
        "COUNT(*) AS patient_count FROM "
        + _pat
        + " p JOIN "
        + _tri
        + " t ON p.trial_id = t.trial_id WHERE t.indication = '"
        + ind
        + "' AND t.phase = '"
        + ph
        + "' AND p.arm = '"
        + ar
        + "'"
    )
    row = spark.sql(sql).collect()[0].asDict()
    if row.get("median_os_days") is not None:
        row["median_os_days"] = float(row["median_os_days"])
    if row.get("median_pfs_days") is not None:
        row["median_pfs_days"] = float(row["median_pfs_days"])
    row["patient_count"] = int(row["patient_count"] or 0)
    return json.dumps(row)
$$
"""
)

# 7 — compare_arms
spark.sql(
    f"""
CREATE OR REPLACE FUNCTION `{catalog}`.`{schema}`.`compare_arms`(trial_id STRING, metric STRING)
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Compares treatment arms within a trial on the specified metric. Valid metrics: ae_rate, median_os, median_pfs, discontinuation_rate. Returns JSON array of {{arm, metric_value, patient_count}}.'
AS $$
from pyspark.sql import SparkSession
import json

def compare_arms(trial_id, metric):
    spark = SparkSession.builder.getOrCreate()
    _pat = {pat!r}
    _ae = {ae!r}
    tid = str(trial_id).replace("'", "''")
    m = str(metric).strip().lower()
    if m == "ae_rate":
        sql = (
            "SELECT p.arm, "
            "(COUNT(DISTINCT CASE WHEN ae.patient_id IS NOT NULL THEN p.patient_id END) "
            "/ CAST(COUNT(DISTINCT p.patient_id) AS DOUBLE)) AS metric_value, "
            "COUNT(DISTINCT p.patient_id) AS patient_count FROM "
            + _pat
            + " p LEFT JOIN "
            + _ae
            + " ae ON p.patient_id = ae.patient_id AND p.trial_id = ae.trial_id "
            "WHERE p.trial_id = '"
            + tid
            + "' GROUP BY p.arm ORDER BY p.arm"
        )
    elif m == "median_os":
        sql = (
            "SELECT arm, PERCENTILE_APPROX(overall_survival_days, 0.5) AS metric_value, "
            "COUNT(*) AS patient_count FROM "
            + _pat
            + " WHERE trial_id = '"
            + tid
            + "' GROUP BY arm ORDER BY arm"
        )
    elif m == "median_pfs":
        sql = (
            "SELECT arm, PERCENTILE_APPROX(progression_free_survival_days, 0.5) AS metric_value, "
            "COUNT(*) AS patient_count FROM "
            + _pat
            + " WHERE trial_id = '"
            + tid
            + "' GROUP BY arm ORDER BY arm"
        )
    elif m == "discontinuation_rate":
        sql = (
            "SELECT arm, "
            "(SUM(CASE WHEN discontinuation_reason IS NOT NULL AND discontinuation_reason <> 'Completed' "
            "THEN 1 ELSE 0 END) / CAST(COUNT(*) AS DOUBLE)) AS metric_value, "
            "COUNT(*) AS patient_count FROM "
            + _pat
            + " WHERE trial_id = '"
            + tid
            + "' GROUP BY arm ORDER BY arm"
        )
    else:
        return json.dumps({{
            "error": "invalid_metric",
            "metric": metric,
            "allowed": ["ae_rate", "median_os", "median_pfs", "discontinuation_rate"],
        }})
    rows = []
    for r in spark.sql(sql).collect():
        d = r.asDict()
        mv = d.get("metric_value")
        if mv is not None:
            d["metric_value"] = float(mv)
        d["patient_count"] = int(d["patient_count"] or 0)
        rows.append(d)
    return json.dumps(rows)
$$
"""
)

# 8 — get_enrollment_funnel
spark.sql(
    f"""
CREATE OR REPLACE FUNCTION `{catalog}`.`{schema}`.`get_enrollment_funnel`(trial_id STRING)
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Returns the enrollment funnel for a trial: total patients, completed count, and breakdown by discontinuation reason. Useful for assessing trial health and dropout patterns.'
AS $$
from pyspark.sql import SparkSession
import json

def get_enrollment_funnel(trial_id):
    spark = SparkSession.builder.getOrCreate()
    _pat = {pat!r}
    _site = {site!r}
    tid = str(trial_id).replace("'", "''")
    enrolled_row = spark.sql(
        "SELECT COUNT(*) AS enrolled FROM "
        + _pat
        + " WHERE trial_id = '"
        + tid
        + "'"
    ).collect()[0]
    completed_row = spark.sql(
        "SELECT COUNT(*) AS completed FROM "
        + _pat
        + " WHERE trial_id = '"
        + tid
        + "' AND discontinuation_reason = 'Completed'"
    ).collect()[0]
    discontinued_row = spark.sql(
        "SELECT COUNT(*) AS discontinued FROM "
        + _pat
        + " WHERE trial_id = '"
        + tid
        + "' AND discontinuation_reason IS NOT NULL AND discontinuation_reason <> 'Completed'"
    ).collect()[0]
    sf_row = spark.sql(
        "SELECT COALESCE(SUM(CAST(ROUND(enrollment_rate * screen_failure_rate * 100) AS BIGINT)), 0) "
        "AS screen_failure_count FROM "
        + _site
        + " WHERE trial_id = '"
        + tid
        + "'"
    ).collect()[0]
    brk_df = spark.sql(
        "SELECT discontinuation_reason, COUNT(*) AS n FROM "
        + _pat
        + " WHERE trial_id = '"
        + tid
        + "' AND discontinuation_reason IS NOT NULL GROUP BY discontinuation_reason"
    )
    breakdown = {{(r["discontinuation_reason"] or "UNKNOWN"): int(r["n"]) for r in brk_df.collect()}}
    out = {{
        "trial_id": trial_id,
        "screen_failure_count": int(sf_row["screen_failure_count"] or 0),
        "enrolled": int(enrolled_row["enrolled"] or 0),
        "completed": int(completed_row["completed"] or 0),
        "discontinued": int(discontinued_row["discontinued"] or 0),
        "discontinuation_breakdown": breakdown,
    }}
    return json.dumps(out)
$$
"""
)

print(f"Registered 8 Python UDFs in `{catalog}`.`{schema}`.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verification
# MAGIC
# MAGIC List the new routines and call one function against a live `trial_id`.

# COMMAND ----------

import json

fnames = [
    "get_ae_summary",
    "get_patient_cohort",
    "get_lab_trends",
    "get_site_performance",
    "search_protocol_amendments",
    "get_survival_stats",
    "compare_arms",
    "get_enrollment_funnel",
]

listed = spark.sql(
    f"""
SELECT routine_name
FROM `{catalog}`.information_schema.routines
WHERE routine_catalog = '{catalog}'
  AND routine_schema = '{schema}'
  AND routine_name IN ({", ".join("'" + f + "'" for f in fnames)})
ORDER BY routine_name
"""
)
print("Registered routines (from information_schema):")
listed.show(truncate=False)

sample_tid = spark.sql(f"SELECT trial_id FROM {_fq(catalog, schema, 'trials')} LIMIT 1").collect()[0][0]
print(f"Sample trial_id: {sample_tid}")

esc = str(sample_tid).replace("'", "''")
ae_json = spark.sql(
    f"SELECT `{catalog}`.`{schema}`.`get_ae_summary`('{esc}', 3) AS ae_json"
).collect()[0]["ae_json"]

print("get_ae_summary sample (grade_threshold=3):")
if ae_json is None:
    print(
        "NULL returned (Python UDF may have failed silently or is unsupported on this cluster runtime)."
    )
else:
    print(json.dumps(json.loads(ae_json), indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice
# MAGIC
# MAGIC Function docstrings are the tool descriptions the LLM sees when deciding which function to call. The quality of these descriptions directly affects tool selection accuracy. Compare the verbose docstrings here with the intentionally minimal versions in A-01 to see how tool description quality changes agent behavior.
