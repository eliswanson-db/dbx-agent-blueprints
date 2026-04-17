# Databricks notebook source
# MAGIC %md
# MAGIC # R-06: UC Functions in Front of RAG
# MAGIC
# MAGIC Let the LLM choose among registered Unity Catalog functions (typed inputs/outputs) via tool-calling, execute them for deterministic structured slices, then optionally call RAG with the enriched context (e.g. known nct_ids, arm labels, dates).
# MAGIC
# MAGIC **Teaching Point:** UC functions are guardrailed, schema-stable tools compared to free-form NL-to-SQL--predictable IO and fewer surprise side effects, at the cost of covering only pre-modeled operations.
# MAGIC
# MAGIC **Eval Focus:** ToolCallCorrectness (right function, valid args), ToolCallEfficiency (minimal redundant calls).

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk databricks-langchain mlflow langchain-core databricks-vectorsearch
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1: Conceptual Framing
# MAGIC
# MAGIC Instead of letting the model invent SQL, you expose a small menu of UC functions--`get_ae_summary`, `get_enrollment_stats`, etc.--that return JSON-friendly rows. The LLM plans *which tool* to use, not arbitrary joins, which tightens evals and production monitoring.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

from langchain_core.messages import HumanMessage, SystemMessage
import json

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

PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]
llm = get_llm()

TOOL_PROMPT = """You have access to these Unity Catalog functions:
{fn_list}

Call the most relevant function(s) by emitting JSON: {{"function": "<name>", "args": {{...}}}}
If no function fits, say NONE.

Question: {question}"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Bind tools to the chat model, loop: model emits tool calls -> execute via `WorkspaceClient.functions` or SQL `SELECT catalog.schema.fn(...)` -> feed tool results back -> when done, optionally run vector search conditioned on tool outputs -> final answer.

# COMMAND ----------

def _execute_uc_fn(fn_name: str, args: dict) -> str:
    """Execute a UC function via SQL SELECT."""
    arg_strs = ", ".join(f"'{v}'" if isinstance(v, str) else str(v) for v in args.values())
    sql = f"SELECT `{catalog}`.`{schema}`.`{fn_name.split('.')[-1]}`({arg_strs}) AS result"
    rows = execute_read_sql(sql, catalog, schema)
    return rows[0]["result"] if rows else "(no result)"


def _approach(question: str) -> BenchmarkPrediction:
    fn_list = "\n".join(f"- {fn}" for fn in UC_FUNCTIONS)
    prompt = TOOL_PROMPT.format(fn_list=fn_list, question=question)
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=prompt)])
    plan_text = resp.content if isinstance(resp.content, str) else str(resp.content)

    tool_calls = []
    tool_results = []
    for line in plan_text.split("\n"):
        line = line.strip()
        if line.startswith("{") and "function" in line:
            try:
                call = json.loads(line)
                fn_name = call["function"]
                args = call.get("args", {})
                result = _execute_uc_fn(fn_name, args)
                tool_calls.append({"function": fn_name, "args": args})
                tool_results.append(result)
            except (json.JSONDecodeError, KeyError, Exception) as e:
                tool_results.append(f"(error: {e})")

    rag_chunks = []
    if tool_results:
        rag_query = f"{question} (context: {' '.join(str(r)[:200] for r in tool_results)})"
    else:
        rag_query = question
    rag_rows = vs_search(PROTOCOL_VS_INDEX, rag_query, VS_COLUMNS, num_results=3)
    rag_chunks = [r.get("rationale_text", "") for r in rag_rows]

    synthesis_prompt = (
        f"Tool results:\n{json.dumps(tool_results, indent=2, default=str)}\n\n"
        f"Protocol context:\n{format_chunks(rag_chunks)}\n\n"
        f"Question: {question}\nAnswer:"
    )
    final = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=synthesis_prompt)])
    answer = final.content if isinstance(final.content, str) else str(final.content)

    return BenchmarkPrediction(answer=answer, tool_calls=tool_calls, retrieved_context=rag_chunks)


predict_fn = make_predict_fn(_approach, "R06")

demo = predict_fn("What is the adverse event summary for trial ONCO-301 with grade 3 or higher?")
print(demo["answer"][:1200])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Compare **argument errors** vs. Genie-style SQL slips--UC functions often fail fast with type errors, which is easier to catch than a subtly wrong `WHERE` clause.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC Ask for an analytic that is *not* wrapped by any UC function--e.g. a novel cohort definition that needs an ad-hoc join. The model may loop on wrong tools, return "cannot do," or hallucinate by overfitting RAG chunks.

# COMMAND ----------

uncovered_q = (
    "What is the correlation between lab result values and adverse event grades "
    "across all Phase II breast cancer trials?"
)
fail = predict_fn(uncovered_q)
print("=== Failure: uncovered capability ===")
print(fail["answer"][:1200])
print("\nTool calls attempted:", fail.get("tool_calls", []))

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC The failure mode is **coverage**, not safety: functions trade flexibility for determinism. That's why teams pair a thin function layer with Genie or governed SQL for edge cases.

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

import mlflow, json
from langchain_core.messages import HumanMessage, SystemMessage

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]
UC_FUNCTIONS = [f"{catalog}.{schema}.{fn}" for fn in [
    "get_ae_summary", "get_enrollment_funnel", "get_lab_trends",
    "get_site_performance", "get_patient_cohort", "search_protocol_amendments",
    "get_survival_stats", "compare_arms",
]]
llm = get_llm()

TOOL_PROMPT = """You have access to these Unity Catalog functions:
{fn_list}
Call the most relevant function(s) by emitting JSON: {{"function": "<name>", "args": {{...}}}}
If no function fits, say NONE.
Question: {question}"""


def _execute_uc_fn(fn_name, args):
    arg_strs = ", ".join(f"'{v}'" if isinstance(v, str) else str(v) for v in args.values())
    sql = f"SELECT `{catalog}`.`{schema}`.`{fn_name.split('.')[-1]}`({arg_strs}) AS result"
    rows = execute_read_sql(sql, catalog, schema)
    return rows[0]["result"] if rows else "(no result)"


def _approach(question: str) -> BenchmarkPrediction:
    fn_list = "\n".join(f"- {fn}" for fn in UC_FUNCTIONS)
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=TOOL_PROMPT.format(fn_list=fn_list, question=question))])
    plan_text = resp.content if isinstance(resp.content, str) else str(resp.content)
    tool_calls, tool_results = [], []
    for line in plan_text.split("\n"):
        line = line.strip()
        if line.startswith("{") and "function" in line:
            try:
                call = json.loads(line)
                result = _execute_uc_fn(call["function"], call.get("args", {}))
                tool_calls.append(call)
                tool_results.append(result)
            except Exception as e:
                tool_results.append(f"(error: {e})")
    rag_rows = vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=3)
    chunks = [r.get("rationale_text", "") for r in rag_rows]
    synth = f"Tool results:\n{json.dumps(tool_results, default=str)}\nProtocol context:\n{format_chunks(chunks)}\nQuestion: {question}\nAnswer:"
    final = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=synth)])
    return BenchmarkPrediction(answer=final.content if isinstance(final.content, str) else str(final.content), tool_calls=tool_calls, retrieved_context=chunks)


predict_fn = make_predict_fn(_approach, "R06")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/R06_uc_functions_rag")
with mlflow.start_run(run_name="R06_uc_functions_rag"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("R06"))
display(results.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Expect excellent tool metrics when questions map to your catalog of functions; expect sharp drops when eval items require operations you never exposed--use that gap to prioritize new UC functions vs. looser SQL.
