# Databricks notebook source
# MAGIC %md
# MAGIC # R-09: UC Functions + RAG Context -> Genie Enhancement
# MAGIC
# MAGIC Run UC functions to extract a structured cohort slice, run RAG for protocol narrative, then **do not** answer from those alone--compose both into Genie's instruction/context field via the API so Genie reasons with enriched grounding while still generating warehouse-faithful SQL.
# MAGIC
# MAGIC **Teaching Point:** The most capable single-agent retrieval often treats functions and RAG as *context enrichers for the structured engine* (Genie), not as competing oracles. Genie stays the execution backbone; enrichment reduces ambiguity and wrong-table choices.
# MAGIC
# MAGIC **Eval Focus:** Delta vs. bare Genie (R-03)--Correctness and ToolCallCorrectness on the same structured-heavy eval slice.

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
# MAGIC Bare Genie sees only the user utterance and space metadata. By injecting a concise, cited bundle--trial IDs, key dates, inclusion snippets--you shrink the search space for SQL and align ambiguous terms ("the suspended trial we discussed") with concrete keys Genie can filter on.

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

UC_FUNCTIONS = [
    f"{catalog}.{schema}.get_patient_cohort",
    f"{catalog}.{schema}.get_ae_summary",
    f"{catalog}.{schema}.get_enrollment_funnel",
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Execute tool calls or fixed function invocations for cohort facts -> retrieve top-k chunks (optionally filtered by nct_id from step one) -> build a short structured preamble -> start or continue Genie with the user question plus preamble in the appropriate message/instruction slot -> return Genie's answer.

# COMMAND ----------

def _build_enrichment(question: str) -> str:
    """Gather UC function outputs + RAG chunks into a concise preamble."""
    enrichment_parts = []

    # UC function context
    for fn in UC_FUNCTIONS:
        fn_short = fn.split(".")[-1]
        try:
            sql = f"SELECT `{catalog}`.`{schema}`.`{fn_short}`() AS result"
            rows = execute_read_sql(sql, catalog, schema)
            if rows:
                enrichment_parts.append(f"[{fn_short}]: {str(rows[0]['result'])[:500]}")
        except Exception:
            pass

    # RAG context
    rag_rows = vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=3)
    for r in rag_rows:
        txt = r.get("rationale_text", "")[:300]
        tid = r.get("trial_id", "?")
        enrichment_parts.append(f"[protocol {tid}]: {txt}")

    return "\n".join(enrichment_parts)


def _approach(question: str) -> BenchmarkPrediction:
    if not genie_space_id:
        return BenchmarkPrediction(answer="Set genie_space_id widget first.")

    preamble = _build_enrichment(question)
    enriched_question = f"Context from UC functions and protocol amendments:\n{preamble}\n\nQuestion: {question}"

    genie_out = query_genie(genie_space_id, enriched_question)
    answer = (genie_out.get("answer") or "").strip()
    rt = genie_out.get("result_table")
    if rt is not None:
        table_txt = format_rows_as_text(rt) if isinstance(rt, list) else str(rt)
        answer = f"{answer}\n\n{table_txt}" if answer else table_txt

    rag_chunks = [r.get("rationale_text", "") for r in vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=3)]

    return BenchmarkPrediction(
        answer=answer or "(empty)",
        retrieved_context=rag_chunks,
        sql_generated=genie_out.get("sql"),
        tool_calls=[{"function": fn, "args": {}} for fn in UC_FUNCTIONS],
    )


predict_fn = make_predict_fn(_approach, "R09")

if genie_space_id:
    demo = predict_fn("What Phase III NSCLC trials have safety-related protocol amendments?")
    print(demo["answer"][:1200])
else:
    print("Set genie_space_id to run the demo.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Compare Genie's SQL *before and after* enrichment on tricky prompts--enrichment should reduce wrong-table or wrong-status filters when those facts were only present in tools or chunks.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC Overstuff the instruction field with noisy RAG chunks (high k, irrelevant sections). Genie may attend to narrative red herrings and produce overcomplicated SQL or ignore the clearest structured hints--showing enrichment must be *curated*, not maximal.

# COMMAND ----------

if genie_space_id:
    noisy_rows = vs_search(PROTOCOL_VS_INDEX, "everything about all trials", VS_COLUMNS, num_results=20)
    noisy_preamble = "\n".join(r.get("rationale_text", "")[:200] for r in noisy_rows)
    bloated_q = f"Context (verbose):\n{noisy_preamble}\n\nQuestion: How many trials are recruiting?"
    noisy_out = query_genie(genie_space_id, bloated_q)
    print("=== Bloated enrichment ===")
    print("SQL:", noisy_out.get("sql", "(none)"))
    print("Answer:", (noisy_out.get("answer") or "")[:600])

    minimal_out = query_genie(genie_space_id, "How many trials are recruiting?")
    print("\n=== Minimal (no enrichment) ===")
    print("SQL:", minimal_out.get("sql", "(none)"))
    print("Answer:", (minimal_out.get("answer") or "")[:600])
else:
    print("Set genie_space_id to run failure demo.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC More context is not free: **signal-to-noise** in the Genie instruction window matters as much as in the chat model. Summarize tool outputs aggressively before injection.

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
genie_space_id = dbutils.widgets.get("genie_space_id").strip()
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]
llm = get_llm()
UC_FUNCTIONS = [f"{catalog}.{schema}.{fn}" for fn in ["get_patient_cohort", "get_ae_summary", "get_enrollment_funnel"]]


def _build_enrichment(question):
    parts = []
    for fn in UC_FUNCTIONS:
        fn_short = fn.split(".")[-1]
        try:
            rows = execute_read_sql(f"SELECT `{catalog}`.`{schema}`.`{fn_short}`() AS result", catalog, schema)
            if rows:
                parts.append(f"[{fn_short}]: {str(rows[0]['result'])[:500]}")
        except Exception:
            pass
    for r in vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=3):
        parts.append(f"[protocol {r.get('trial_id', '?')}]: {r.get('rationale_text', '')[:300]}")
    return "\n".join(parts)


def _approach(question):
    if not genie_space_id:
        return BenchmarkPrediction(answer="Set genie_space_id widget first.")
    preamble = _build_enrichment(question)
    genie_out = query_genie(genie_space_id, f"Context:\n{preamble}\n\nQuestion: {question}")
    answer = (genie_out.get("answer") or "").strip()
    chunks = [r.get("rationale_text", "") for r in vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=3)]
    return BenchmarkPrediction(answer=answer or "(empty)", retrieved_context=chunks, sql_generated=genie_out.get("sql"), tool_calls=[{"function": fn, "args": {}} for fn in UC_FUNCTIONS])


predict_fn = make_predict_fn(_approach, "R09")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/R09_enriched_genie")
with mlflow.start_run(run_name="R09_enriched_genie"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("R09"))
display(results.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Expect positive deltas where questions needed entity disambiguation or protocol nuance to choose the right filter; near-zero or negative deltas where the user prompt was already precise--use that pattern to decide when to pay enrichment latency.
