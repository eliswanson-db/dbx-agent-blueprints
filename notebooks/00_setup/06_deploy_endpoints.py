# Databricks notebook source
# MAGIC %md
# MAGIC # Deploy Approach Serving Endpoints
# MAGIC
# MAGIC Logs each selected approach as a **ChatAgent** MLflow model, registers it in
# MAGIC Unity Catalog, and deploys via `agents.deploy()`.
# MAGIC
# MAGIC Each approach module in `agents/` exposes `invoke(question) -> dict`.
# MAGIC This notebook wraps each in a generic ChatAgent, so adding a new approach only
# MAGIC requires writing the module -- no deployment code changes.

# COMMAND ----------

# MAGIC %pip install -U -qqqq mlflow databricks-sdk databricks-agents databricks-langchain databricks-vectorsearch langchain-core langgraph dspy-ai
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "eswanson_demo", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("approaches", "R01,R02,R03,A01,A02,A03,A04,A06", "Comma-separated short_ids (R01, A02, ...)")
dbutils.widgets.text("sql_warehouse_id", "", "SQL Warehouse ID")
dbutils.widgets.text("genie_space_id", "", "Genie Space ID (for R03/R04/R09)")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
approach_ids = [a.strip() for a in dbutils.widgets.get("approaches").split(",") if a.strip()]
sql_warehouse_id = dbutils.widgets.get("sql_warehouse_id").strip()
genie_space_id = dbutils.widgets.get("genie_space_id").strip()

# Auto-resolve genie_space_id from genie_config table if not provided
if not genie_space_id:
    try:
        _gc_rows = spark.sql(
            f"SELECT space_id FROM `{catalog}`.`{schema}`.`genie_config` "
            "WHERE space_name = 'genie_trials_analytics' LIMIT 1"
        ).collect()
        if _gc_rows and _gc_rows[0][0]:
            genie_space_id = str(_gc_rows[0][0])
            print(f"Auto-resolved genie_space_id: {genie_space_id}")
    except Exception as e:
        print(f"Could not read genie_config: {e}")

# Bridge widget params to env vars so agent modules work during log_model() validation
import os
os.environ["CATALOG"] = catalog
os.environ["SCHEMA"] = schema
os.environ["SQL_WAREHOUSE_ID"] = sql_warehouse_id
os.environ["LLM_ENDPOINT"] = "databricks-claude-sonnet-4-6"
os.environ["GENIE_SPACE_ID"] = genie_space_id

# COMMAND ----------

# MAGIC %md
# MAGIC ## Approach Module Registry

# COMMAND ----------

import sys

_nb_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
_bundle_root = os.path.normpath(os.path.join(_nb_dir, "..", ".."))
if _bundle_root not in sys.path:
    sys.path.insert(0, _bundle_root)

from backend.models.approach import deploy_specs

APPROACH_MODULES = deploy_specs()

targets = {k: v for k, v in APPROACH_MODULES.items() if k in approach_ids}
if not targets:
    raise ValueError(f"No matching approaches for {approach_ids}. Available: {list(APPROACH_MODULES.keys())}")

print(f"Will deploy: {list(targets.keys())}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generic ChatAgent Wrapper
# MAGIC
# MAGIC Inherits from `mlflow.pyfunc.ChatAgent` for typed input/output and
# MAGIC automatic signature inference. No manual `ModelSignature` needed.

# COMMAND ----------

import uuid
import importlib
import mlflow
from mlflow.pyfunc import ChatAgent
from mlflow.types.agent import ChatAgentMessage, ChatAgentResponse

class ApproachChatAgent(ChatAgent):
    """Generic ChatAgent that delegates to an approach module's invoke()."""

    def __init__(self, module_path: str):
        self._module_path = module_path
        self._invoke = None

    def load_context(self, context):
        # Some agent modules do heavy init at import time (UCFunctionToolkit,
        # vector search client). During log_model() validation this will fail
        # because infra env vars aren't set yet. Guard the import so logging
        # still succeeds; predict() handles _invoke=None below.
        try:
            mod = importlib.import_module(self._module_path)
            self._invoke = mod.invoke
        except Exception as e:
            print(f"[deploy] load_context skipped for {self._module_path}: {e}")
            self._invoke = None

    def predict(self, messages, context=None, custom_inputs=None):
        question = ""
        for m in reversed(messages):
            if m.role == "user":
                question = m.content or ""
                break

        token_count = 0
        if self._invoke is None:
            answer = "(module not loaded -- check load_context logs)"
        else:
            try:
                result = self._invoke(question)
                answer = result.get("answer", str(result))
                token_count = int(result.get("token_count", 0) or 0)
            except Exception as e:
                print(f"[deploy] predict failed for {self._module_path}: {e}")
                answer = f"(predict error: {e})"

        if token_count > 0:
            answer = f"{answer}\n\n[agentbench_tokens:{token_count}]"

        return ChatAgentResponse(
            messages=[ChatAgentMessage(
                role="assistant",
                content=answer,
                id=str(uuid.uuid4()),
            )],
            finish_reason="stop",
        )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log and Register Models

# COMMAND ----------

from mlflow.models.resources import (
    DatabricksServingEndpoint,
    DatabricksVectorSearchIndex,
    DatabricksGenieSpace,
    DatabricksSQLWarehouse,
    DatabricksFunction,
    DatabricksTable,
)

LLM_ENDPOINT = "databricks-claude-sonnet-4-6"
VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_METADATA_INDEX = f"{catalog}.{schema}.vs_table_metadata"
UC_FUNCTIONS = [
    f"{catalog}.{schema}.get_ae_summary",
    f"{catalog}.{schema}.get_enrollment_funnel",
    f"{catalog}.{schema}.get_lab_trends",
    f"{catalog}.{schema}.get_site_performance",
    f"{catalog}.{schema}.get_patient_cohort",
    f"{catalog}.{schema}.search_protocol_amendments",
    f"{catalog}.{schema}.get_survival_stats",
    f"{catalog}.{schema}.compare_arms",
]
TABLES = [
    f"{catalog}.{schema}.{t}" for t in
    ["trials", "patients", "adverse_events", "lab_results", "protocol_amendments", "site_performance"]
]

# Declare every resource any approach might need. agents.deploy() uses this
# to grant permissions to the endpoint's service principal.
ALL_RESOURCES = [
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
    DatabricksVectorSearchIndex(index_name=VS_INDEX),
    DatabricksVectorSearchIndex(index_name=VS_METADATA_INDEX),
] + ([DatabricksSQLWarehouse(warehouse_id=sql_warehouse_id)] if sql_warehouse_id else []
) + ([DatabricksGenieSpace(genie_space_id=genie_space_id)] if genie_space_id else []
) + [DatabricksFunction(function_name=fn) for fn in UC_FUNCTIONS
] + [DatabricksTable(table_name=t) for t in TABLES]

mlflow.set_experiment(f"/Users/{dbutils.notebook.entry_point.getDbutils().notebook().getContext().userName().get()}/agentbench_endpoint_deployment")

registered = {}

for approach_id, spec in targets.items():
    print(f"\n{'='*60}")
    print(f"Logging {approach_id}: {spec['endpoint_name']}")
    print(f"{'='*60}")

    uc_model_name = f"{catalog}.evals.{spec['endpoint_name'].replace('-', '_')}"
    base_deps = ["mlflow", "databricks-sdk", "databricks-agents"]
    all_deps = list(set(base_deps + spec["pip_extra"]))
    agents_dir = os.path.join(_bundle_root, "agents")

    with mlflow.start_run(run_name=f"deploy_{approach_id}") as run:
        mlflow.log_param("approach_id", approach_id)
        mlflow.log_param("module_path", spec["module"])
        mlflow.log_param("endpoint_name", spec["endpoint_name"])

        model_info = mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=ApproachChatAgent(module_path=spec["module"]),
            code_paths=[agents_dir],
            pip_requirements=all_deps,
            registered_model_name=uc_model_name,
            input_example={"messages": [{"role": "user", "content": "How many Phase III NSCLC trials are recruiting?"}]},
            resources=ALL_RESOURCES,
        )
        latest_version = model_info.registered_model_version
        print(f"  Model URI: {model_info.model_uri}")
        print(f"  Registered: {uc_model_name} v{latest_version}")
        registered[approach_id] = {
            "uc_model": uc_model_name,
            "version": str(latest_version),
            "endpoint_name": spec["endpoint_name"],
        }

print(f"\nRegistered {len(registered)} models.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Deploy Serving Endpoints via Agent Framework
# MAGIC
# MAGIC `agents.deploy()` handles endpoint creation/update, auth passthrough,
# MAGIC tracing, and inference tables automatically.

# COMMAND ----------

from databricks import agents
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

env_vars = {
    "CATALOG": catalog,
    "SCHEMA": schema,
    "SQL_WAREHOUSE_ID": sql_warehouse_id,
    "LLM_ENDPOINT": LLM_ENDPOINT,
    "GENIE_SPACE_ID": genie_space_id,
}

# Clean up stale endpoints so agents.deploy() creates fresh single-entity endpoints
for approach_id, info in registered.items():
    endpoint_name = info["endpoint_name"]
    try:
        existing = w.serving_endpoints.get(endpoint_name)
        entity_count = len(existing.config.served_entities or [])
        if entity_count > 1:
            print(f"Deleting stale endpoint {endpoint_name} ({entity_count} entities)")
            w.serving_endpoints.delete(endpoint_name)
    except Exception:
        pass

for approach_id, info in registered.items():
    endpoint_name = info["endpoint_name"]
    uc_model = info["uc_model"]
    version = info["version"]

    print(f"\nDeploying {endpoint_name} -> {uc_model} v{version}")
    deployment = agents.deploy(
        uc_model,
        version,
        endpoint_name=endpoint_name,
        scale_to_zero=True,
        environment_vars=env_vars,
    )
    print(f"  Query endpoint: {deployment.query_endpoint}")

print(f"\nAll {len(registered)} endpoints deploying (may take ~10-15 min to become ready).")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC - Each approach is wrapped in a `ChatAgent` subclass with typed input/output
# MAGIC - MLflow auto-infers the model signature -- no manual `ModelSignature` needed
# MAGIC - `agents.deploy()` handles endpoint lifecycle, auth passthrough, and tracing
# MAGIC - The `resources` parameter enables automatic authentication for the LLM endpoint
# MAGIC
# MAGIC **To add a new approach:**
# MAGIC 1. Create `agents/retrieval/rXX_name.py` or `agents/aXX_name/agent.py` with `invoke(question) -> dict`
# MAGIC 2. Add an entry to `deploy_specs()` in `backend/models/approach.py`
# MAGIC 3. Run this notebook with the new approach ID
