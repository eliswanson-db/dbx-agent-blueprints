# Databricks notebook source
# MAGIC %md
# MAGIC # A-01: ReAct Agent (LangChain/Databricks)
# MAGIC
# MAGIC A **ReAct** loop interleaves natural-language *reasoning* with *actions*: the LLM emits a thought, picks a tool (here, Unity Catalog-registered functions exposed via LangChain on Databricks), observes the tool output, and repeats until it can answer or hits a step limit. MLflow GenAI tracing captures each thought/action/observation span so you can audit the trajectory like a program trace.
# MAGIC
# MAGIC **Teaching Point:** ReAct is the default mental model for "agentic" tool use: explicit reasoning steps make failures easier to debug than a single opaque completion, but **early tool errors poison the scratchpad**--the model often doubles down instead of recovering.
# MAGIC
# MAGIC **Eval Focus:** Tool-call correctness, step efficiency, retrieval groundedness, and trace-level debugging in MLflow (compare failed vs. successful ReAct paths).

# COMMAND ----------

# MAGIC %pip install -U -qqqq langgraph databricks-langchain databricks-agents mlflow databricks-sdk langchain-core databricks-vectorsearch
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
# MAGIC **Architecture.** A ReAct agent maintains a growing transcript: user goal -> (Thought -> Action -> Observation)\* -> Final Answer. On Databricks, "actions" are typically UC functions or SQL-backed tools wired through `databricks-langchain`; LangGraph can implement the same loop with clearer state boundaries. **MLflow** should wrap the outer `invoke` so each tool call and LLM generation becomes a child span--this is how you answer "why did it call `lookup_trial` three times?"
# MAGIC
# MAGIC **Why this pattern wins.** Partial observability: stakeholders can read the chain-of-thought-style trace and map each tool call to governed data. **Where it hurts.** The model has no built-in rollback: a wrong entity ID or empty SQL result is treated as ground truth in subsequent thoughts.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import mlflow
from databricks_langchain import ChatDatabricks, UCFunctionToolkit
from langgraph.prebuilt import create_react_agent

mlflow.langchain.autolog()

UC_FUNCTION_NAMES = [
    f"{catalog}.{schema}.get_ae_summary",
    f"{catalog}.{schema}.get_enrollment_funnel",
    f"{catalog}.{schema}.get_lab_trends",
    f"{catalog}.{schema}.get_site_performance",
    f"{catalog}.{schema}.get_patient_cohort",
    f"{catalog}.{schema}.search_protocol_amendments",
    f"{catalog}.{schema}.get_survival_stats",
    f"{catalog}.{schema}.compare_arms",
]

REACT_SYSTEM = (
    "You are a clinical trial analyst with access to Unity Catalog functions. "
    "Think step-by-step: reason about what data you need, call the appropriate tool, "
    "observe the result, and repeat until you can provide a complete answer. "
    "Cite specific data points from tool outputs."
)

llm = get_llm()
uc_toolkit = UCFunctionToolkit(function_names=UC_FUNCTION_NAMES)
react_agent = create_react_agent(llm, uc_toolkit.tools, prompt=REACT_SYSTEM)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC 1. Register or discover UC SQL/functions that answer structured questions (e.g. trial lookup, enrollment stats).
# MAGIC 2. Build a LangChain tool list and a ReAct-style prompt (or use a prebuilt agent executor / LangGraph `create_react_agent` pattern).
# MAGIC 3. Wrap execution in `mlflow.langchain.autolog()` and run one multi-hop question that requires >=2 tools.
# MAGIC 4. Open the MLflow UI and expand the trace: verify Thought/Action/Observation ordering and latency per step.

# COMMAND ----------

def _approach(question: str) -> BenchmarkPrediction:
    result = react_agent.invoke({"messages": [{"role": "user", "content": question}]})
    messages = result.get("messages", [])
    answer = messages[-1].content if messages else ""
    tool_calls = [
        {"function": m.name, "args": getattr(m, "artifact", {})}
        for m in messages if hasattr(m, "name") and m.name
    ]
    rag_chunks = [str(m.content)[:500] for m in messages if hasattr(m, "name") and m.name]
    return BenchmarkPrediction(answer=answer, tool_calls=tool_calls, retrieved_context=rag_chunks or None)


predict_fn = make_predict_fn(_approach, "A01")

demo = predict_fn("What is the adverse event profile for Phase III NSCLC trials? Show grade 3+ events.")
print(demo["answer"][:1200])
print("\nTool calls:", demo.get("tool_calls", []))

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Expert insight: **Tool schemas are the real API.** Small ambiguities in argument names or row shapes become systematic wrong-tool or wrong-arg failures. Also watch **duplicate tool calls**: the model often retries identical actions when the observation is empty--without a circuit breaker you burn latency and quota while the trace looks "busy but stuck."

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC **Scenario: cascading early error.** Ask a question that requires (a) resolving an ambiguous trial acronym, then (b) joining to a second function for outcomes. Seed the first tool to return **empty** or a **wrong trial_id** (e.g. typo in widget, or filter that matches zero rows). Do not correct the model mid-flight.
# MAGIC
# MAGIC **Expected behavior.** Later thoughts treat the bad ID as canonical; the second tool runs on garbage; the final answer may still sound confident. This demos **error propagation** in scratchpad-based agents--distinct from a one-shot hallucination.

# COMMAND ----------

fail_q = (
    "Look up trial ONCO-FAKE-999 and get its adverse event summary for grade 2+. "
    "Then compare enrollment stats across its sites."
)
fail_out = predict_fn(fail_q)
print("=== Cascading error demo ===")
print(fail_out["answer"][:1200])
print("\nTool calls:", fail_out.get("tool_calls", []))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 4: Evaluation Run
# MAGIC
# MAGIC Run `mlflow.genai.evaluate()` on a small held-out set of multi-step clinical questions. Scorers should include tool-call correctness (did it invoke the right UC function with parseable args?) and groundedness on any RAG sidecar if present. Compare runs with and without a **validation tool** (e.g. "check trial_id exists") to quantify cascade reduction.

# COMMAND ----------

# MAGIC %run ../evals/E01_scorer_definitions

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import mlflow
from databricks_langchain import ChatDatabricks, UCFunctionToolkit
from langgraph.prebuilt import create_react_agent

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

mlflow.langchain.autolog()

UC_FUNCTION_NAMES = [f"{catalog}.{schema}.{fn}" for fn in [
    "get_ae_summary", "get_enrollment_funnel", "get_lab_trends", "get_site_performance",
    "get_patient_cohort", "search_protocol_amendments", "get_survival_stats", "compare_arms",
]]
llm = get_llm()
uc_toolkit = UCFunctionToolkit(function_names=UC_FUNCTION_NAMES)
react_agent = create_react_agent(llm, uc_toolkit.tools, prompt=(
    "You are a clinical trial analyst. Think step-by-step, call tools, observe, repeat."
))


def _approach(question: str) -> BenchmarkPrediction:
    result = react_agent.invoke({"messages": [{"role": "user", "content": question}]})
    messages = result.get("messages", [])
    answer = messages[-1].content if messages else ""
    tool_calls = [{"function": m.name} for m in messages if hasattr(m, "name") and m.name]
    return BenchmarkPrediction(answer=answer, tool_calls=tool_calls)


predict_fn = make_predict_fn(_approach, "A01")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/A01_react_agent")
with mlflow.start_run(run_name="A01_react_agent"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("A01"))
display(results.metrics)
