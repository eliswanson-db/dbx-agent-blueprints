# Databricks notebook source
# MAGIC %md
# MAGIC # R-04: Genie + RAG Fusion
# MAGIC
# MAGIC Call Genie for structured trial analytics and, in parallel or sequence, run vector search over protocol chunks--then merge both result types in a single synthesis LLM call with explicit instructions to reconcile SQL facts with narrative evidence.
# MAGIC
# MAGIC **Teaching Point:** Fusion retrieval is not just "run two tools"--heterogeneous results need disciplined merging (contradictions, units, trial IDs). Synthesis quality dominates user trust.
# MAGIC
# MAGIC **Eval Focus:** Correctness on hybrid questions that require both structured metrics and protocol text.

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk databricks-vectorsearch databricks-langchain mlflow langchain-core
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("genie_space_id", "", "Genie Space ID")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
genie_space_id = dbutils.widgets.get("genie_space_id").strip()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1: Conceptual Framing
# MAGIC
# MAGIC Hybrid clinical questions often need *how many* from the warehouse and *why / under what criteria* from protocols. Neither modality alone is sufficient; fusion introduces alignment work--matching NCT IDs, resolving time windows, and refusing to invent bridge facts.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

from langchain_core.messages import HumanMessage, SystemMessage

PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]
TOP_K = 5

llm = get_llm()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Execute Genie for the full question (or a structured sub-question), retrieve top-k protocol chunks with the same question, pass `{genie_answer, sql_or_table_summary, chunks}` into one synthesis prompt with a short merge rubric (prefer SQL for counts, prefer chunks for inclusion language).

# COMMAND ----------

FUSION_PROMPT = """You are synthesizing two sources for a clinical trial question.

SOURCE A — Structured (Genie/SQL):
{genie_answer}

SOURCE B — Protocol narrative (vector search):
{rag_context}

Rules:
- For counts, dates, and numeric aggregates: prefer SOURCE A (SQL-backed).
- For inclusion criteria, rationale, and qualitative detail: prefer SOURCE B.
- If sources conflict, state the discrepancy explicitly.

Question: {question}
Answer:"""


def _approach(question: str) -> BenchmarkPrediction:
    genie_out = {"answer": "(genie_space_id not set)", "sql": None, "result_table": None}
    if genie_space_id:
        genie_out = query_genie(genie_space_id, question)
    genie_answer = genie_out.get("answer") or ""
    genie_sql = genie_out.get("sql")

    rows = vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=TOP_K)
    chunks = [r.get("rationale_text", "") for r in rows]
    rag_context = format_chunks(chunks)

    prompt = FUSION_PROMPT.format(genie_answer=genie_answer, rag_context=rag_context, question=question)
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=prompt)])
    answer = resp.content if isinstance(resp.content, str) else str(resp.content)

    return BenchmarkPrediction(
        answer=answer,
        retrieved_context=chunks,
        sql_generated=genie_sql,
    )


predict_fn = make_predict_fn(_approach, "R04")

demo_q = "How many Phase III NSCLC trials are recruiting, and what are the key inclusion criteria?"
demo = predict_fn(demo_q)
print(demo["answer"][:1500])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Watch for **double-counting** or **overconfident blending**--e.g. Genie says 12 trials while chunks discuss a superseded amendment. Good fusion models cite which source supports which clause.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC Use a question where structured and unstructured sources *almost* agree but differ on a key criterion (e.g. status in DB vs. "suspended" language only in protocol). A weak merger may average contradictions into a wrong single answer.

# COMMAND ----------

conflict_q = (
    "Is trial ONCO-301 still recruiting? The protocol amendment mentions a temporary suspension "
    "due to safety signals, but the database status field may not yet reflect this."
)
conflict_out = predict_fn(conflict_q)
print("=== Fusion on conflicting sources ===")
print(conflict_out["answer"][:1500])
print("\n--- SQL from Genie ---")
print(conflict_out.get("sql_generated", "(none)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Failure teaches that fusion needs **explicit contradiction handling** ("Sources disagree: A says X, B says Y")--not just concatenation. That's a product and safety requirement, not an LLM nicety.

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
from langchain_core.messages import HumanMessage, SystemMessage

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
genie_space_id = dbutils.widgets.get("genie_space_id").strip()

PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]
TOP_K = 5
llm = get_llm()

FUSION_PROMPT = """You are synthesizing two sources for a clinical trial question.

SOURCE A -- Structured (Genie/SQL):
{genie_answer}

SOURCE B -- Protocol narrative (vector search):
{rag_context}

Rules:
- For counts, dates, and numeric aggregates: prefer SOURCE A (SQL-backed).
- For inclusion criteria, rationale, and qualitative detail: prefer SOURCE B.
- If sources conflict, state the discrepancy explicitly.

Question: {question}
Answer:"""


def _approach(question: str) -> BenchmarkPrediction:
    genie_out = {"answer": "(genie_space_id not set)", "sql": None}
    if genie_space_id:
        genie_out = query_genie(genie_space_id, question)
    rows = vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=TOP_K)
    chunks = [r.get("rationale_text", "") for r in rows]
    prompt = FUSION_PROMPT.format(
        genie_answer=genie_out.get("answer", ""),
        rag_context=format_chunks(chunks),
        question=question,
    )
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=prompt)])
    return BenchmarkPrediction(
        answer=resp.content if isinstance(resp.content, str) else str(resp.content),
        retrieved_context=chunks,
        sql_generated=genie_out.get("sql"),
    )


predict_fn = make_predict_fn(_approach, "R04")

eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/R04_genie_rag_fusion")
with mlflow.start_run(run_name="R04_genie_rag_fusion"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("R04"))
display(results.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Hybrid evals should beat Genie-only on narrative facets and beat RAG-only on aggregates--if not, inspect merge prompts and alignment (nct_id linking) before tuning retrieval k.
