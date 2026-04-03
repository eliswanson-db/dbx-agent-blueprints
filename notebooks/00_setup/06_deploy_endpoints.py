# Databricks notebook source
# MAGIC %md
# MAGIC # Deploy Approach Serving Endpoints
# MAGIC
# MAGIC Logs each selected approach as a ChatAgent MLflow model, registers it in
# MAGIC Unity Catalog, and deploys (or updates) a model serving endpoint.
# MAGIC
# MAGIC **Scalable pattern:** Each approach module in `agents/` exposes `invoke(question) -> dict`.
# MAGIC This notebook wraps each in a generic `ChatAgent` pyfunc, so adding a new approach only
# MAGIC requires writing the module -- no deployment code changes.
# MAGIC
# MAGIC **Teaching Point:** Agent deployment on Databricks is model-centric: log code + deps
# MAGIC as an MLflow model, register in UC for governance, then serve. The same endpoint
# MAGIC contract (chat completions) lets the benchmark runner treat all approaches uniformly.

# COMMAND ----------

# MAGIC %pip install -U -qqqq mlflow databricks-sdk databricks-agents databricks-langchain databricks-vectorsearch langchain-core langgraph
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("approaches", "R01,R02,R03", "Comma-separated approach IDs to deploy")
dbutils.widgets.text("sql_warehouse_id", "", "SQL Warehouse ID")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
approach_ids = [a.strip() for a in dbutils.widgets.get("approaches").split(",") if a.strip()]
sql_warehouse_id = dbutils.widgets.get("sql_warehouse_id").strip()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Approach Module Registry
# MAGIC
# MAGIC Maps approach short_id to its module path and endpoint name.
# MAGIC Retrieval approaches live in `agents/retrieval/`, agent approaches in `agents/`.

# COMMAND ----------

APPROACH_MODULES = {
    "R01": {
        "module": "agents.retrieval.r01_prompt_stuffing",
        "endpoint_name": "agentbench-r01-prompt-stuffing",
        "pip_extra": ["databricks-langchain", "langchain-core"],
    },
    "R02": {
        "module": "agents.retrieval.r02_simple_rag",
        "endpoint_name": "agentbench-r02-simple-rag",
        "pip_extra": ["databricks-langchain", "langchain-core", "databricks-vectorsearch"],
    },
    "R03": {
        "module": "agents.retrieval.r03_genie_tool",
        "endpoint_name": "agentbench-r03-genie-tool",
        "pip_extra": [],
    },
    "A01": {
        "module": "agents.react_agent.agent",
        "endpoint_name": "agentbench-a01-react-agent",
        "pip_extra": ["databricks-langchain", "langchain-core", "langgraph"],
    },
    "A04": {
        "module": "agents.simple_router.agent",
        "endpoint_name": "agentbench-a04-simple-router",
        "pip_extra": ["databricks-langchain", "langchain-core", "databricks-vectorsearch"],
    },
}

targets = {k: v for k, v in APPROACH_MODULES.items() if k in approach_ids}
if not targets:
    raise ValueError(f"No matching approaches for {approach_ids}. Available: {list(APPROACH_MODULES.keys())}")

print(f"Will deploy: {list(targets.keys())}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generic ChatAgent Wrapper
# MAGIC
# MAGIC A single pyfunc class that dynamically imports the approach module and
# MAGIC delegates to its `invoke()` function. Environment variables configure
# MAGIC catalog, schema, warehouse, etc.

# COMMAND ----------

import mlflow
import os, sys, json
from mlflow.models import ModelSignature
from mlflow.types.llm import ChatCompletionRequest, ChatCompletionResponse

_nb_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
_bundle_root = os.path.normpath(os.path.join(_nb_dir, "..", ".."))
if _bundle_root not in sys.path:
    sys.path.insert(0, _bundle_root)

CHAT_SIGNATURE = ModelSignature(
    inputs=ChatCompletionRequest(),
    outputs=ChatCompletionResponse(),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generic ChatAgent PythonModel

# COMMAND ----------

import importlib

class ApproachChatAgent(mlflow.pyfunc.PythonModel):
    """Generic wrapper that delegates to an approach module's invoke()."""

    def __init__(self, module_path: str):
        self._module_path = module_path
        self._invoke = None

    def load_context(self, context):
        mod = importlib.import_module(self._module_path)
        self._invoke = mod.invoke

    def predict(self, context, model_input, params=None):
        import pandas as pd
        if isinstance(model_input, pd.DataFrame):
            rows = model_input.to_dict(orient="records")
            messages = rows[0].get("messages", rows) if rows else []
        elif isinstance(model_input, dict):
            messages = model_input.get("messages", [model_input])
        else:
            messages = model_input if isinstance(model_input, list) else []

        question = ""
        for m in reversed(messages if isinstance(messages, list) else []):
            if isinstance(m, dict) and m.get("role") == "user":
                question = m.get("content", "")
                break
        if not question and messages:
            last = messages[-1] if isinstance(messages, list) else messages
            question = last.get("content", str(last)) if isinstance(last, dict) else str(last)

        result = self._invoke(question)
        answer = result.get("answer", str(result))

        return {
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }],
        }

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log and Register Models

# COMMAND ----------

mlflow.set_experiment(f"/Shared/agentbench/endpoint_deployment")

mc = mlflow.MlflowClient()
registered = {}

for approach_id, spec in targets.items():
    print(f"\n{'='*60}")
    print(f"Deploying {approach_id}: {spec['endpoint_name']}")
    print(f"{'='*60}")

    uc_model_name = f"{catalog}.evals.{spec['endpoint_name'].replace('-', '_')}"
    base_deps = ["mlflow", "databricks-sdk"]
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
            signature=CHAT_SIGNATURE,
            registered_model_name=uc_model_name,
            input_example={"messages": [{"role": "user", "content": "How many Phase III NSCLC trials are recruiting?"}]},
        )
        latest_version = mc.get_registered_model(uc_model_name).latest_versions[0].version
        print(f"  Model URI: {model_info.model_uri}")
        print(f"  Registered: {uc_model_name} (version {latest_version})")
        registered[approach_id] = {"uc_model": uc_model_name, "run_id": run.info.run_id, "version": str(latest_version)}

print(f"\nRegistered {len(registered)} models.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create / Update Serving Endpoints

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    ServedEntityInput,
)

w = WorkspaceClient()

env_vars = {
    "CATALOG": catalog,
    "SCHEMA": schema,
    "SQL_WAREHOUSE_ID": sql_warehouse_id,
    "LLM_ENDPOINT": "databricks-meta-llama-3-3-70b-instruct",
}

for approach_id, info in registered.items():
    spec = targets[approach_id]
    endpoint_name = spec["endpoint_name"]
    uc_model = info["uc_model"]

    print(f"\nConfiguring endpoint: {endpoint_name} -> {uc_model}")

    served_entity = ServedEntityInput(
        entity_name=uc_model,
        entity_version=info["version"],
        workload_size="Small",
        scale_to_zero_enabled=True,
        environment_vars={k: f"{{{{secrets/agentbench/{k}}}}}" if "SECRET" in k else v for k, v in env_vars.items()},
    )
    config = EndpointCoreConfigInput(served_entities=[served_entity])

    try:
        existing = w.serving_endpoints.get(endpoint_name)
        print(f"  Updating existing endpoint...")
        w.serving_endpoints.update_config(name=endpoint_name, served_entities=[served_entity])
    except Exception:
        print(f"  Creating new endpoint...")
        w.serving_endpoints.create(
            name=endpoint_name,
            config=config,
        )

    print(f"  Endpoint '{endpoint_name}' configured (may take ~10-15 min to become ready).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify Endpoint Status

# COMMAND ----------

import time

print("Checking endpoint readiness (will poll for up to 5 minutes)...\n")
for approach_id, info in registered.items():
    endpoint_name = targets[approach_id]["endpoint_name"]
    deadline = time.time() + 300
    while time.time() < deadline:
        try:
            ep = w.serving_endpoints.get(endpoint_name)
            state = ep.state.ready.value if ep.state and ep.state.ready else "UNKNOWN"
            if state == "READY":
                print(f"  {endpoint_name}: READY")
                break
            print(f"  {endpoint_name}: {state} (waiting...)")
        except Exception as e:
            print(f"  {endpoint_name}: error checking status - {e}")
            break
        time.sleep(30)
    else:
        print(f"  {endpoint_name}: still not ready after 5 min (deployment continues in background)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Each approach is packaged as a self-contained MLflow pyfunc model:
# MAGIC - The `agents/` directory is included via `code_paths` so the approach module is available at inference time
# MAGIC - Environment variables (`CATALOG`, `SCHEMA`, `SQL_WAREHOUSE_ID`, `LLM_ENDPOINT`) configure runtime behavior
# MAGIC - The generic `ApproachChatAgent` wrapper means adding a new approach only requires writing the module
# MAGIC
# MAGIC **To add a new approach:**
# MAGIC 1. Create `agents/retrieval/rXX_name.py` or `agents/aXX_name/agent.py` with `invoke(question) -> dict`
# MAGIC 2. Add an entry to `APPROACH_MODULES` in this notebook
# MAGIC 3. Run this notebook with the new approach ID
