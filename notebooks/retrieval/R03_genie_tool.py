# Databricks notebook source
# MAGIC %md
# MAGIC # R-03: Genie Tool
# MAGIC
# MAGIC Route the full natural-language question to `genie_trials_analytics` via the Genie Conversation API and return the SQL-backed answer as the agent response—no vector search in the loop.
# MAGIC
# MAGIC **Teaching Point:** NL-to-SQL via Genie excels at aggregations, filters, and governed structured queries; it is weaker when the user needs synthesis over long unstructured protocol prose or nuanced inclusion-language reasoning.
# MAGIC
# MAGIC **Eval Focus:** ToolCallCorrectness (space / conversation routing), answer accuracy on structured questions.

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk mlflow databricks-langchain databricks-vectorsearch
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("genie_space_id", "", "Genie space ID")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
genie_space_id = dbutils.widgets.get("genie_space_id").strip()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1: Conceptual Framing
# MAGIC
# MAGIC Genie turns questions into warehouse-accurate results against curated tables and metrics. You trade control over exact SQL shape for speed and governance—ideal when the gold answer is a rowset or aggregate from Unity Catalog, not a paragraph from a PDF.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

GENIE_TIMEOUT_S = 120
if not genie_space_id:
    print("Set the genie_space_id widget to your Genie space ID before calling Genie.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Instantiate `WorkspaceClient` (or Genie API client), start or continue a conversation, post the user message, poll until completion, extract assistant text and/or attached query results, return as the final answer.

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------


def _approach(question: str) -> BenchmarkPrediction:
    if not genie_space_id:
        return BenchmarkPrediction(answer="Missing genie_space_id widget.", sql_generated=None)
    out = query_genie(genie_space_id, question, timeout_s=GENIE_TIMEOUT_S)
    answer = (out.get("answer") or "").strip()
    rt = out.get("result_table")
    if rt is not None:
        table_txt = format_rows_as_text(rt) if isinstance(rt, list) else str(rt)
        answer = f"{answer}\n\n{table_txt}" if answer else table_txt
    sql = out.get("sql")
    return BenchmarkPrediction(answer=answer or "(empty)", sql_generated=sql)


predict_fn = make_predict_fn(_approach, "R03")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Inspect Genie's generated SQL when allowed—it's the ground truth for whether the question was *interpreted* as structured. Small wording changes ("active" vs "recruiting") can flip filters.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC Ask a question that depends on protocol narrative: e.g. nuanced exclusion criteria wording, or "summarize the ethical considerations section." Genie may return empty, irrelevant SQL, or a generic message because the signal lives in unstructured chunks, not in relational columns.

# COMMAND ----------

_vague = "What's the overall picture?"
if genie_space_id:
    _fail = query_genie(genie_space_id, _vague, timeout_s=GENIE_TIMEOUT_S)
    display(_fail)
else:
    print("Skip failure demo: genie_space_id not set.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Structured-tool strength becomes a weakness when the schema doesn't encode the knowledge. This motivates R-04/R-09-style enrichment rather than forcing every question through SQL.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 4: Evaluation Run
# MAGIC
# MAGIC Run `mlflow.genai.evaluate()` with the shared scorer set and log results.

# COMMAND ----------

# MAGIC %run ../evals/E01_scorer_definitions

# COMMAND ----------

import mlflow

genie_space_id = dbutils.widgets.get("genie_space_id").strip()
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

GENIE_TIMEOUT_S = 120


def _approach(question: str) -> BenchmarkPrediction:
    if not genie_space_id:
        return BenchmarkPrediction(answer="Missing genie_space_id widget.", sql_generated=None)
    out = query_genie(genie_space_id, question, timeout_s=GENIE_TIMEOUT_S)
    answer = (out.get("answer") or "").strip()
    rt = out.get("result_table")
    if rt is not None:
        table_txt = format_rows_as_text(rt) if isinstance(rt, list) else str(rt)
        answer = f"{answer}\n\n{table_txt}" if answer else table_txt
    sql = out.get("sql")
    return BenchmarkPrediction(answer=answer or "(empty)", sql_generated=sql)


_traced = make_predict_fn(_approach, "R03")


def predict_fn(question: str):
    row = _traced(question)
    row["response"] = row.get("answer", "")
    return row


def _expectations(row: dict) -> dict:
    ex = {}
    ef = row.get("expected_facts")
    if ef is not None:
        if hasattr(ef, "tolist"):
            ef = ef.tolist()
        ex["expected_facts"] = list(ef)
    gts = row.get("ground_truth_sql")
    if gts:
        ex["ground_truth_sql"] = str(gts)
    return ex


rows = load_eval_dataset(catalog, schema)


def _eval_row(r: dict) -> dict:
    item = {"inputs": {"question": r["question"]}}
    ex = _expectations(r)
    if ex:
        item["expectations"] = ex
    return item


eval_data = [_eval_row(r) for r in rows]
ensure_mlflow_request_ids(eval_data)

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment("/Shared/agentbench")

results = mlflow.genai.evaluate(
    data=eval_data,
    predict_fn=predict_fn,
    scorers=get_scorers("R03"),
)
display(results.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Expect a sharp split: high accuracy on counting, filtering, and trend questions over trial tables; low scores on unstructured summarization. Use this as the baseline Genie column when comparing to R-09 enrichment.
