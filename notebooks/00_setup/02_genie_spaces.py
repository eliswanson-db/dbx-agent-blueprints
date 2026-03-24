# Databricks notebook source
# MAGIC %md
# MAGIC # Genie Space Setup Guide
# MAGIC
# MAGIC This notebook documents the creation of two Genie spaces for AgentBench.
# MAGIC Genie spaces are configured via the Databricks UI, but the Genie **API** is
# MAGIC called programmatically by agent notebooks. This guide walks through both.
# MAGIC
# MAGIC | Genie Space | Backing Tables | Focus |
# MAGIC |-------------|---------------|-------|
# MAGIC | `genie_trials_analytics` | trials, patients, adverse_events, lab_results | Clinical analytics: incidence rates, cohort filters, survival stats |
# MAGIC | `genie_operations` | site_performance, protocol_amendments (metadata) | Operational: enrollment rates, query rates, site deviations |

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("sql_warehouse_id", "9f4807aa9999e7f4", "SQL Warehouse ID")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
sql_warehouse_id = dbutils.widgets.get("sql_warehouse_id")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Create Genie Space via UI
# MAGIC
# MAGIC Navigate to **Genie** in the left sidebar of the Databricks workspace.
# MAGIC
# MAGIC ### Genie Space 1: `genie_trials_analytics`
# MAGIC
# MAGIC 1. Click **New Genie Space**
# MAGIC 2. Name: `genie_trials_analytics`
# MAGIC 3. SQL Warehouse: select your serverless SQL warehouse
# MAGIC 4. Add tables:
# MAGIC    - `agentbench.clinical_trials.trials`
# MAGIC    - `agentbench.clinical_trials.patients`
# MAGIC    - `agentbench.clinical_trials.adverse_events`
# MAGIC    - `agentbench.clinical_trials.lab_results`
# MAGIC 5. Click **Save**
# MAGIC
# MAGIC ### Genie Space 2: `genie_operations`
# MAGIC
# MAGIC 1. Click **New Genie Space**
# MAGIC 2. Name: `genie_operations`
# MAGIC 3. Add tables:
# MAGIC    - `agentbench.clinical_trials.site_performance`
# MAGIC    - `agentbench.clinical_trials.protocol_amendments`
# MAGIC 4. Click **Save**

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Add Instructions (Example SQL Queries)
# MAGIC
# MAGIC In each Genie Space, click the **Instructions** tab and add these example queries.
# MAGIC These train Genie's NL-to-SQL on domain patterns.
# MAGIC
# MAGIC ### genie_trials_analytics — Example Instructions
# MAGIC
# MAGIC ```sql
# MAGIC -- Count of trials by phase and status
# MAGIC SELECT phase, status, COUNT(*) AS trial_count
# MAGIC FROM agentbench.clinical_trials.trials
# MAGIC GROUP BY phase, status ORDER BY phase, trial_count DESC;
# MAGIC
# MAGIC -- Median overall survival by indication for Phase III trials
# MAGIC SELECT t.indication,
# MAGIC        PERCENTILE_APPROX(p.overall_survival_days, 0.5) AS median_os_days
# MAGIC FROM agentbench.clinical_trials.patients p
# MAGIC JOIN agentbench.clinical_trials.trials t ON p.trial_id = t.trial_id
# MAGIC WHERE t.phase = 'Phase III'
# MAGIC GROUP BY t.indication ORDER BY median_os_days DESC;
# MAGIC
# MAGIC -- Grade 3+ adverse event rate per trial
# MAGIC SELECT ae.trial_id,
# MAGIC        COUNT(DISTINCT ae.patient_id) AS patients_with_grade3plus,
# MAGIC        COUNT(DISTINCT p.patient_id) AS total_patients,
# MAGIC        ROUND(COUNT(DISTINCT ae.patient_id) / COUNT(DISTINCT p.patient_id), 3) AS ae_rate
# MAGIC FROM agentbench.clinical_trials.adverse_events ae
# MAGIC JOIN agentbench.clinical_trials.patients p ON ae.trial_id = p.trial_id
# MAGIC WHERE ae.grade >= 3
# MAGIC GROUP BY ae.trial_id ORDER BY ae_rate DESC;
# MAGIC
# MAGIC -- Patient cohort: NSCLC, ECOG ≤ 1, prior platinum therapy
# MAGIC SELECT p.*
# MAGIC FROM agentbench.clinical_trials.patients p
# MAGIC JOIN agentbench.clinical_trials.trials t ON p.trial_id = t.trial_id
# MAGIC WHERE t.indication = 'NSCLC'
# MAGIC   AND p.ecog_score <= 1
# MAGIC   AND t.prior_therapy_required = 'platinum';
# MAGIC
# MAGIC -- Hematologic AE incidence by SOC
# MAGIC SELECT soc, grade, COUNT(*) AS event_count
# MAGIC FROM agentbench.clinical_trials.adverse_events
# MAGIC WHERE soc = 'Blood'
# MAGIC GROUP BY soc, grade ORDER BY grade;
# MAGIC
# MAGIC -- Lab result trends: mean WBC by visit window
# MAGIC SELECT FLOOR(visit_day / 30) AS month,
# MAGIC        ROUND(AVG(value), 2) AS mean_wbc
# MAGIC FROM agentbench.clinical_trials.lab_results
# MAGIC WHERE test_name = 'WBC'
# MAGIC GROUP BY month ORDER BY month;
# MAGIC
# MAGIC -- Discontinuation reasons by arm
# MAGIC SELECT arm, discontinuation_reason, COUNT(*) AS n
# MAGIC FROM agentbench.clinical_trials.patients
# MAGIC WHERE discontinuation_reason IS NOT NULL
# MAGIC GROUP BY arm, discontinuation_reason ORDER BY arm, n DESC;
# MAGIC
# MAGIC -- Progression-free survival comparison across arms for a trial
# MAGIC SELECT arm,
# MAGIC        PERCENTILE_APPROX(progression_free_survival_days, 0.5) AS median_pfs,
# MAGIC        COUNT(*) AS n
# MAGIC FROM agentbench.clinical_trials.patients
# MAGIC WHERE trial_id = 'NCT00000001'
# MAGIC GROUP BY arm;
# MAGIC
# MAGIC -- Flagged lab results (H or L) by test name
# MAGIC SELECT test_name, flag, COUNT(*) AS n
# MAGIC FROM agentbench.clinical_trials.lab_results
# MAGIC WHERE flag IN ('H', 'L')
# MAGIC GROUP BY test_name, flag ORDER BY n DESC;
# MAGIC
# MAGIC -- Top 10 most common adverse event terms
# MAGIC SELECT ae_term, COUNT(*) AS occurrence
# MAGIC FROM agentbench.clinical_trials.adverse_events
# MAGIC GROUP BY ae_term ORDER BY occurrence DESC LIMIT 10;
# MAGIC ```
# MAGIC
# MAGIC ### genie_operations — Example Instructions
# MAGIC
# MAGIC ```sql
# MAGIC -- Screen failure rate by country
# MAGIC SELECT country, ROUND(AVG(screen_failure_rate), 3) AS avg_screen_failure
# MAGIC FROM agentbench.clinical_trials.site_performance
# MAGIC GROUP BY country ORDER BY avg_screen_failure DESC;
# MAGIC
# MAGIC -- Sites with highest protocol deviation counts
# MAGIC SELECT site_id, trial_id, protocol_deviation_count
# MAGIC FROM agentbench.clinical_trials.site_performance
# MAGIC ORDER BY protocol_deviation_count DESC LIMIT 20;
# MAGIC
# MAGIC -- Enrollment rate by trial
# MAGIC SELECT trial_id, ROUND(AVG(enrollment_rate), 2) AS avg_enrollment_rate, COUNT(*) AS site_count
# MAGIC FROM agentbench.clinical_trials.site_performance
# MAGIC GROUP BY trial_id ORDER BY avg_enrollment_rate DESC;
# MAGIC
# MAGIC -- Protocol amendments by type
# MAGIC SELECT amendment_type, COUNT(*) AS amendment_count
# MAGIC FROM agentbench.clinical_trials.protocol_amendments
# MAGIC GROUP BY amendment_type ORDER BY amendment_count DESC;
# MAGIC
# MAGIC -- Amendments per trial (most amended trials)
# MAGIC SELECT trial_id, COUNT(*) AS amendment_count, MAX(version_number) AS latest_version
# MAGIC FROM agentbench.clinical_trials.protocol_amendments
# MAGIC GROUP BY trial_id ORDER BY amendment_count DESC LIMIT 20;
# MAGIC
# MAGIC -- Data query rate vs enrollment rate (site quality)
# MAGIC SELECT site_id, trial_id, enrollment_rate, data_query_rate,
# MAGIC        ROUND(data_query_rate / NULLIF(enrollment_rate, 0), 3) AS query_per_enrolled
# MAGIC FROM agentbench.clinical_trials.site_performance
# MAGIC ORDER BY query_per_enrolled DESC LIMIT 20;
# MAGIC
# MAGIC -- Sites in EU with high screen failure
# MAGIC SELECT site_id, trial_id, country, screen_failure_rate
# MAGIC FROM agentbench.clinical_trials.site_performance
# MAGIC WHERE country IN ('UK', 'Germany', 'France')
# MAGIC   AND screen_failure_rate > 0.25
# MAGIC ORDER BY screen_failure_rate DESC;
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Add Column Descriptions and Synonyms
# MAGIC
# MAGIC In each Genie Space's **Instructions**, add a glossary section:
# MAGIC
# MAGIC ```
# MAGIC Column synonyms and glossary:
# MAGIC - "AE" or "adverse event" → adverse_events table
# MAGIC - "OS" or "overall survival" → overall_survival_days column
# MAGIC - "PFS" or "progression-free survival" → progression_free_survival_days column
# MAGIC - "ECOG" or "performance status" → ecog_score column
# MAGIC - "Grade 3+" means grade >= 3 in adverse_events
# MAGIC - "hematologic" AEs → soc = 'Blood'
# MAGIC - "GI" AEs → soc = 'Gastrointestinal'
# MAGIC - "screen failure" → screen_failure_rate in site_performance
# MAGIC - "protocol deviation" → protocol_deviation_count
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Verify Genie API Access
# MAGIC
# MAGIC After creating both spaces, retrieve the space IDs from the URL
# MAGIC (e.g., `https://<workspace>/genie/rooms/<space_id>`) and test API access below.

# COMMAND ----------

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

# Replace these with your actual Genie space IDs from the UI
GENIE_TRIALS_SPACE_ID = dbutils.widgets.get("genie_trials_space_id") if "genie_trials_space_id" in [w.name for w in dbutils.widgets.getAll()] else "REPLACE_ME"
GENIE_OPS_SPACE_ID = "REPLACE_ME"

print(f"Trials analytics space ID: {GENIE_TRIALS_SPACE_ID}")
print(f"Operations space ID:       {GENIE_OPS_SPACE_ID}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Test: Ask Genie a question via API

# COMMAND ----------

def ask_genie(space_id: str, question: str, timeout_seconds: int = 60) -> dict:
    """Send a question to a Genie space and poll for the response."""
    import time

    conversation = w.genie.create_conversation(space_id=space_id)
    message = w.genie.create_message(
        space_id=space_id,
        conversation_id=conversation.conversation_id,
        content=question,
    )

    msg_id = message.message_id
    start = time.time()
    while time.time() - start < timeout_seconds:
        result = w.genie.get_message(
            space_id=space_id,
            conversation_id=conversation.conversation_id,
            message_id=msg_id,
        )
        if result.status in ("COMPLETED", "FAILED"):
            return {"status": result.status, "result": result}
        time.sleep(2)
    return {"status": "TIMEOUT"}

# COMMAND ----------

if GENIE_TRIALS_SPACE_ID != "REPLACE_ME":
    test_result = ask_genie(
        GENIE_TRIALS_SPACE_ID,
        "How many Phase III NSCLC trials are currently recruiting?"
    )
    print(f"Genie response status: {test_result['status']}")
else:
    print("Set GENIE_TRIALS_SPACE_ID to test API access.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Genie spaces are created via UI but queried via the SDK's `genie` API.
# MAGIC The API is asynchronous — you send a message and poll for completion.
# MAGIC This polling pattern is wrapped in `genie_client.py` in the backend service layer.
# MAGIC
# MAGIC The example SQL instructions are critical: they teach Genie the query patterns
# MAGIC specific to this schema. Without them, Genie may generate syntactically valid
# MAGIC but semantically wrong SQL (e.g., confusing `overall_survival_days` with a binary
# MAGIC alive/dead flag). The column synonyms prevent common user-facing terminology
# MAGIC mismatches.
