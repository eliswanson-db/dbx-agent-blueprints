# Databricks notebook source
# MAGIC %md
# MAGIC # R-08: Planning THEN Retrieval vs. Retrieval THEN Planning
# MAGIC
# MAGIC **Pattern A (Plan-first):** LLM emits an explicit retrieval plan (steps, sub-queries, which tools)--execute steps in order. **Pattern B (Retrieve-first):** broad RAG sweep on the vague question, then refine a plan from evidence, then targeted follow-up retrieval.
# MAGIC
# MAGIC **Teaching Point:** Plan-first is sample-efficient on well-specified questions (clear entities, metrics, trial IDs). Retrieve-first is more robust when the question is ambiguous--broad recall prevents locking onto the wrong plan early. The performance gap *reverses* across question types; that's the artifact to measure.
# MAGIC
# MAGIC **Eval Focus:** Correctness split by question type--ambiguous vs. well-specified buckets in the shared eval set.

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk databricks-vectorsearch databricks-langchain mlflow langchain-core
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
# MAGIC Ordering is a control problem: planning with too little evidence overfits intent; retrieving without a plan wastes tokens and confuses synthesis. Clinical users mix precise analyst questions with exploratory phrasing--your orchestration should not assume one dominant style.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import json
from langchain_core.messages import HumanMessage, SystemMessage

PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]
llm = get_llm()

PLAN_PROMPT = """Given the clinical question, produce a JSON retrieval plan:
[{{"step": 1, "action": "sql"|"rag", "query": "..."}}]

Available tables: trials, patients, adverse_events, lab_results, site_performance, protocol_amendments.
RAG index contains protocol amendment rationale text.

Question: {question}
Plan (JSON only):"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Plan-first: one LLM call -> structured plan -> execute vector searches / optional SQL per step -> final answer. Retrieve-first: high-recall RAG with higher k or relaxed filters -> second LLM call proposes refined sub-queries -> second retrieval pass -> answer.

# COMMAND ----------

def _execute_plan_step(step: dict) -> str:
    action = step.get("action", "rag")
    query = step.get("query", "")
    if action == "sql":
        try:
            rows = execute_read_sql(query, catalog, schema)
            return format_rows_as_text(rows, max_chars=4_000)
        except Exception as e:
            return f"(SQL error: {e})"
    rows = vs_search(PROTOCOL_VS_INDEX, query, VS_COLUMNS, num_results=3)
    return format_chunks([r.get("rationale_text", "") for r in rows])


def _plan_first(question: str) -> BenchmarkPrediction:
    """LLM plans retrieval steps, then executes them sequentially."""
    resp = llm.invoke([HumanMessage(content=PLAN_PROMPT.format(question=question))])
    plan_text = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip()
    plan_text = plan_text.strip("```").strip("json\n").strip()
    try:
        plan = json.loads(plan_text)
    except json.JSONDecodeError:
        plan = [{"step": 1, "action": "rag", "query": question}]

    evidence = []
    for step in plan[:5]:
        evidence.append(_execute_plan_step(step))

    synth_prompt = f"Evidence:\n{'---'.join(evidence)}\n\nQuestion: {question}\nAnswer:"
    final = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=synth_prompt)])
    return BenchmarkPrediction(
        answer=final.content if isinstance(final.content, str) else str(final.content),
        retrieved_context=evidence,
    )


def _retrieve_first(question: str) -> BenchmarkPrediction:
    """Broad RAG first, then refine with a second pass."""
    rows = vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=8)
    broad_chunks = [r.get("rationale_text", "") for r in rows]

    refine_prompt = (
        f"Based on this broad evidence:\n{format_chunks(broad_chunks[:4])}\n\n"
        f"Question: {question}\n"
        "Propose 1-2 focused follow-up queries (one per line) to fill gaps:"
    )
    resp = llm.invoke([HumanMessage(content=refine_prompt)])
    followups = [l.strip("- ").strip() for l in resp.content.split("\n") if l.strip() and not l.startswith("#")][:2]

    refined_chunks = []
    for fq in followups:
        r2 = vs_search(PROTOCOL_VS_INDEX, fq, VS_COLUMNS, num_results=3)
        refined_chunks.extend([r.get("rationale_text", "") for r in r2])

    all_chunks = broad_chunks + refined_chunks
    synth = f"Evidence:\n{format_chunks(all_chunks[:10])}\n\nQuestion: {question}\nAnswer:"
    final = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=synth)])
    return BenchmarkPrediction(
        answer=final.content if isinstance(final.content, str) else str(final.content),
        retrieved_context=all_chunks[:10],
    )


predict_plan_first = make_predict_fn(_plan_first, "R08_plan")
predict_retrieve_first = make_predict_fn(_retrieve_first, "R08_retr")
predict_fn = make_predict_fn(_plan_first, "R08")

specific_q = "How many Grade 3+ neutropenia events occurred in Phase III NSCLC trials?"
ambig_q = "Tell me about the cardio trials and their issues."

print("=== Plan-first on specific ===")
print(predict_plan_first(specific_q)["answer"][:600])
print("\n=== Retrieve-first on ambiguous ===")
print(predict_retrieve_first(ambig_q)["answer"][:600])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC On well-specified items, plan-first should use fewer retrieval calls with equal or better Correctness. On ambiguous items, retrieve-first should recover from initial misunderstanding; plan-first may commit to the wrong interpretation up front.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC Use an ambiguous prompt: "Tell me about the cardio trials and their issues." Plan-first may invent a plan around the wrong indication subset; retrieve-first should pull diverse chunks first, then disambiguate in the planning pass.

# COMMAND ----------

print("=== Plan-first on ambiguous (may lock onto wrong plan) ===")
pf = predict_plan_first(ambig_q)
print(pf["answer"][:800])

print("\n=== Retrieve-first on ambiguous (broader initial sweep) ===")
rf = predict_retrieve_first(ambig_q)
print(rf["answer"][:800])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC The reversal is the lesson: **no single ordering dominates**. Consider routers or lightweight classifiers that choose plan-first vs. retrieve-first based on clarity signals.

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
llm = get_llm()

PLAN_PROMPT = """Given the clinical question, produce a JSON retrieval plan:
[{{"step": 1, "action": "sql"|"rag", "query": "..."}}]
Available tables: trials, patients, adverse_events, lab_results, site_performance, protocol_amendments.
Question: {question}
Plan (JSON only):"""


def _execute_plan_step(step):
    action, query = step.get("action", "rag"), step.get("query", "")
    if action == "sql":
        try:
            return format_rows_as_text(execute_read_sql(query, catalog, schema), max_chars=4_000)
        except Exception as e:
            return f"(SQL error: {e})"
    return format_chunks([r.get("rationale_text", "") for r in vs_search(PROTOCOL_VS_INDEX, query, VS_COLUMNS, num_results=3)])


def _plan_first(question):
    resp = llm.invoke([HumanMessage(content=PLAN_PROMPT.format(question=question))])
    plan_text = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip().strip("```").strip("json\n")
    try:
        plan = json.loads(plan_text)
    except json.JSONDecodeError:
        plan = [{"step": 1, "action": "rag", "query": question}]
    evidence = [_execute_plan_step(s) for s in plan[:5]]
    final = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=f"Evidence:\n{'---'.join(evidence)}\nQuestion: {question}\nAnswer:")])
    return BenchmarkPrediction(answer=final.content if isinstance(final.content, str) else str(final.content), retrieved_context=evidence)


predict_fn = make_predict_fn(_plan_first, "R08")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/R08_planning_vs_retrieval")
with mlflow.start_run(run_name="R08_plan_first"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("R08"))
display(results.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Present a small table: Plan-first vs. Retrieve-first x Ambiguous vs. Well-specified. The crossing lines (if present) are the pedagogical payoff--use them to justify adaptive orchestration in production agents.
