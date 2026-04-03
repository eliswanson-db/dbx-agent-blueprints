# Databricks notebook source
# MAGIC %md
# MAGIC # Genie Space Setup (Automated)
# MAGIC
# MAGIC Creates two Genie spaces for AgentBench via the REST API, adds curated SQL
# MAGIC instructions as sample questions, and persists the space IDs to a Delta config
# MAGIC table for downstream notebooks (R03, R04, R05, R09) to read programmatically.
# MAGIC
# MAGIC | Genie Space | Backing Tables | Focus |
# MAGIC |-------------|---------------|-------|
# MAGIC | `genie_trials_analytics` | trials, patients, adverse_events, lab_results | Clinical analytics: incidence rates, cohort filters, survival stats |
# MAGIC | `genie_operations` | site_performance, protocol_amendments | Operational: enrollment rates, query rates, site deviations |

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("sql_warehouse_id", "", "SQL Warehouse ID (blank = auto-detect)")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
sql_warehouse_id = dbutils.widgets.get("sql_warehouse_id").strip()

# COMMAND ----------

from databricks.sdk import WorkspaceClient
import json, time

w = WorkspaceClient()

if not sql_warehouse_id:
    warehouses = w.warehouses.list()
    for wh in sorted(warehouses, key=lambda x: (x.state.value != "RUNNING", x.cluster_size or "")):
        sql_warehouse_id = wh.id
        print(f"Auto-selected warehouse: {wh.name} ({wh.id}, state={wh.state.value})")
        break
    if not sql_warehouse_id:
        raise RuntimeError("No SQL warehouses found. Create one or pass sql_warehouse_id.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Space Definitions

# COMMAND ----------

fq = lambda t: f"{catalog}.{schema}.{t}"

SPACES = [
    {
        "title": "genie_trials_analytics",
        "description": (
            f"Clinical trial analytics over {catalog}.{schema}. "
            "Tables: trials, patients, adverse_events, lab_results. "
            "Supports incidence-rate queries, cohort filtering, survival stats, and AE analysis. "
            "Join on trial_id and patient_id."
        ),
        "table_identifiers": [fq("trials"), fq("patients"), fq("adverse_events"), fq("lab_results")],
        "curated_questions": [
            "How many Phase III NSCLC trials are currently recruiting?",
            "What is the median overall survival for Phase III trials by indication?",
            "What is the Grade 3+ adverse event rate per trial?",
            "Show discontinuation reasons by arm",
            "What are the top 10 most common adverse event terms?",
            "Show flagged lab results by test name",
            "What is the mean WBC trend by month?",
        ],
    },
    {
        "title": "genie_operations",
        "description": (
            f"Operational metrics over {catalog}.{schema}. "
            "Tables: site_performance, protocol_amendments. "
            "Supports enrollment-rate analysis, screen failure rates, protocol deviation counts, "
            "and amendment history. Join on trial_id and site_id."
        ),
        "table_identifiers": [fq("site_performance"), fq("protocol_amendments")],
        "curated_questions": [
            "What is the screen failure rate by country?",
            "Which sites have the highest protocol deviation counts?",
            "What is the average enrollment rate by trial?",
            "How many protocol amendments by type?",
            "Which trials have the most amendments?",
            "Show EU sites with screen failure rate above 25%",
        ],
    },
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create or Update Spaces via REST API

# COMMAND ----------

def _genie_api(method: str, path: str, body: dict = None):
    """Call the Genie REST API through the workspace client."""
    resp = w.api_client.do(method, path, body=body)
    return resp

def find_existing_space(title: str) -> str | None:
    """Search for an existing Genie space by title."""
    try:
        spaces = _genie_api("GET", "/api/2.0/genie/spaces")
        for s in spaces.get("spaces", []):
            if s.get("title") == title:
                return s["space_id"]
    except Exception:
        pass
    return None

def create_or_update_space(spec: dict) -> str:
    title = spec["title"]
    existing_id = find_existing_space(title)

    body = {
        "title": title,
        "description": spec["description"],
        "warehouse_id": sql_warehouse_id,
        "table_identifiers": spec["table_identifiers"],
        "curated_questions": spec["curated_questions"],
    }

    if existing_id:
        print(f"Updating existing space '{title}' ({existing_id})...")
        _genie_api("PATCH", f"/api/2.0/genie/spaces/{existing_id}", body=body)
        return existing_id
    else:
        print(f"Creating space '{title}'...")
        resp = _genie_api("POST", "/api/2.0/genie/spaces", body=body)
        space_id = resp["space_id"]
        print(f"  Created: {space_id}")
        return space_id

# COMMAND ----------

space_ids = {}
for spec in SPACES:
    space_ids[spec["title"]] = create_or_update_space(spec)

print(f"\nSpace IDs: {json.dumps(space_ids, indent=2)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Persist Space IDs to Config Table

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`evals`")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS `{catalog}`.`evals`.`genie_config` (
  space_name STRING,
  space_id STRING,
  updated_at TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Genie space IDs for AgentBench retrieval notebooks'
""")

for name, sid in space_ids.items():
    spark.sql(f"""
    MERGE INTO `{catalog}`.`evals`.`genie_config` AS t
    USING (SELECT '{name}' AS space_name, '{sid}' AS space_id) AS s
    ON t.space_name = s.space_name
    WHEN MATCHED THEN UPDATE SET space_id = s.space_id, updated_at = current_timestamp()
    WHEN NOT MATCHED THEN INSERT (space_name, space_id) VALUES (s.space_name, s.space_id)
    """)

print("Config table updated:")
display(spark.table(f"`{catalog}`.`evals`.`genie_config`"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify: Ask Genie a Test Question

# COMMAND ----------

def ask_genie(space_id: str, question: str, timeout_seconds: int = 60) -> dict:
    """Send a question to a Genie space and poll for the response."""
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

trials_space_id = space_ids.get("genie_trials_analytics")
if trials_space_id:
    test_result = ask_genie(trials_space_id, "How many Phase III NSCLC trials are currently recruiting?")
    print(f"Genie response status: {test_result['status']}")
else:
    print("No trials analytics space found.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Genie spaces are now created programmatically via the REST API. The space IDs are
# MAGIC persisted to `{catalog}.evals.genie_config` so downstream notebooks (R03, R04, R05,
# MAGIC R09) can read them without hardcoded IDs or manual copy-paste.
# MAGIC
# MAGIC The curated questions teach Genie the query patterns specific to this schema.
# MAGIC Without them, Genie may generate syntactically valid but semantically wrong SQL.
