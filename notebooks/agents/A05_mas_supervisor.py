# Databricks notebook source
# MAGIC %md
# MAGIC # A-05: Multi-Agent Supervisor (MAS / Agent Bricks)
# MAGIC
# MAGIC Databricks **Agent Bricks** let you compose Knowledge Assistants, Genie Spaces, and custom agents into a **Supervisor Agent** via the UI. This notebook is primarily **documentation and API testing**--the MAS itself is configured in the Databricks workspace, not in code.
# MAGIC
# MAGIC **Teaching Point:** UI-configured supervisors trade code control for speed of assembly and governed composition. The teaching artifact is understanding *what the supervisor does under the hood*: routing, tool dispatch, and trace aggregation--then verifying it with API calls and MLflow trace inspection.
# MAGIC
# MAGIC **Eval Focus:** End-to-end Correctness on the same eval set (comparing MAS to individual agents A01-A04), plus trace structure analysis (how many sub-agent calls, which routes).

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk mlflow databricks-agents
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("mas_endpoint", "", "MAS Serving Endpoint Name")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
mas_endpoint = dbutils.widgets.get("mas_endpoint").strip()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1: Conceptual Framing
# MAGIC
# MAGIC **Multi-Agent Supervisors** in Databricks orchestrate sub-agents (Knowledge Assistants, Genie, custom agents) through a routing layer. The supervisor:
# MAGIC 1. Receives a user message
# MAGIC 2. Classifies which sub-agent(s) should handle it
# MAGIC 3. Dispatches to sub-agents and collects responses
# MAGIC 4. Synthesizes a final answer
# MAGIC
# MAGIC This is conceptually similar to A04 (Simple Router) but with UI-managed configuration and built-in governance.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Setup and API Testing
# MAGIC
# MAGIC ### Step 1: Create the MAS in the Databricks UI
# MAGIC
# MAGIC 1. Navigate to **Machine Learning > Agents > Create Agent**
# MAGIC 2. Select **Supervisor Agent**
# MAGIC 3. Add sub-agents:
# MAGIC    - A Knowledge Assistant pointing to protocol_amendments (unstructured Q&A)
# MAGIC    - A Genie Space for trial analytics (structured queries)
# MAGIC    - Optionally, a custom UC function agent
# MAGIC 4. Configure routing instructions
# MAGIC 5. Deploy to a serving endpoint
# MAGIC
# MAGIC ### Step 2: Test via API

# COMMAND ----------

from databricks.sdk import WorkspaceClient
import mlflow

w = WorkspaceClient()


def _query_mas(question: str) -> dict:
    """Query the MAS endpoint via the serving API."""
    if not mas_endpoint:
        return {"answer": "Set mas_endpoint widget to test.", "tool_calls": []}

    resp = w.serving_endpoints.query(
        name=mas_endpoint,
        messages=[{"role": "user", "content": question}],
    )
    answer = ""
    if hasattr(resp, "choices") and resp.choices:
        answer = resp.choices[0].message.content
    elif hasattr(resp, "output"):
        answer = str(resp.output)
    return {"answer": answer}


def _approach(question: str) -> BenchmarkPrediction:
    out = _query_mas(question)
    return BenchmarkPrediction(
        answer=out.get("answer", ""),
        tool_calls=out.get("tool_calls", []),
    )


predict_fn = make_predict_fn(_approach, "A05")

if mas_endpoint:
    demo = predict_fn("How many Phase III NSCLC trials are recruiting and what are their key inclusion criteria?")
    print(demo["answer"][:1200])
else:
    print("Set the mas_endpoint widget to the name of your deployed MAS serving endpoint.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Examine the **MLflow traces** for the MAS endpoint:
# MAGIC - How many sub-agent calls were made?
# MAGIC - Which sub-agent(s) handled which part of the question?
# MAGIC - Was the routing decision correct?
# MAGIC - How does latency compare to individual agents?

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC **Scenario: routing ambiguity.** Ask a question that could plausibly be handled by multiple sub-agents. The supervisor may route to the wrong one, or call multiple sub-agents and produce a merged answer that is less precise than a single targeted agent.

# COMMAND ----------

if mas_endpoint:
    ambig = predict_fn(
        "Tell me everything about trial ONCO-301: enrollment numbers, site performance, "
        "and what the latest protocol amendment says about dose modifications."
    )
    print("=== Multi-faceted question ===")
    print(ambig["answer"][:1200])
else:
    print("Set mas_endpoint to run failure demo.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC The supervisor's strength is **breadth** (can route to any sub-agent) but its weakness is **depth** (each sub-agent sees only its slice). Compare with A02/A06 which maintain shared state across retrieval steps.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 4: Evaluation Run
# MAGIC
# MAGIC Run `mlflow.genai.evaluate()` with the shared scorer set and log results.

# COMMAND ----------

# MAGIC %run ../evals/E01_scorer_definitions

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import mlflow
from databricks.sdk import WorkspaceClient

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
mas_endpoint = dbutils.widgets.get("mas_endpoint").strip()
w = WorkspaceClient()


def _approach(question):
    if not mas_endpoint:
        return BenchmarkPrediction(answer="(mas_endpoint not set)")
    resp = w.serving_endpoints.query(name=mas_endpoint, messages=[{"role": "user", "content": question}])
    answer = ""
    if hasattr(resp, "choices") and resp.choices:
        answer = resp.choices[0].message.content
    return BenchmarkPrediction(answer=answer)


predict_fn = make_predict_fn(_approach, "A05")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

if mas_endpoint:
    mlflow.set_experiment("/Shared/agentbench/A05_mas_supervisor")
    with mlflow.start_run(run_name="A05_mas_supervisor"):
        results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("A05"))
    display(results.metrics)
else:
    print("Set mas_endpoint to run evaluation. Skipping.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Compare MAS scores with individual agent scores (A01-A04). The supervisor should perform at or above the best single agent on mixed question types, but may underperform specialized agents on their home turf due to routing overhead.
