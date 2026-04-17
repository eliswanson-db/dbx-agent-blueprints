# Databricks notebook source
# MAGIC %md
# MAGIC # R-05: Parallel vs. Sequential Retrieval
# MAGIC
# MAGIC Compare two orchestrations on the same hybrid clinical question: **Pattern A (Sequential)**--Genie first, then use the structured result to formulate a targeted RAG query and synthesize; **Pattern B (Parallel)**--fan out to Genie and vector search concurrently, then merge.
# MAGIC
# MAGIC **Teaching Point:** Parallel cuts wall-clock latency (max of branches, plus merge) but loses the ability to chain intermediate context into the retrieval query. Sequential is slower but can sharpen embeddings and filters using Genie's output.
# MAGIC
# MAGIC **Eval Focus:** Wall-clock latency and Correctness--plot a latency-quality Pareto frontier across a fixed question set.

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk databricks-vectorsearch databricks-langchain mlflow langgraph langchain-core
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
# MAGIC LangGraph (or asyncio) makes parallel fan-out easy, but not every question decomposes cleanly. When RAG should be conditioned on Genie-discovered trial IDs, sequential dependency is real latency you pay on purpose--not accidental inefficiency.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import asyncio, time
from langchain_core.messages import HumanMessage, SystemMessage
from concurrent.futures import ThreadPoolExecutor

PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]
TOP_K = 5
llm = get_llm()

MERGE_PROMPT = """Synthesize two retrieval sources for a clinical trial question.

Structured (Genie): {genie_answer}

Protocol narrative (RAG): {rag_context}

Prefer SQL-backed numbers for counts; prefer protocol text for criteria/rationale.
If sources conflict, state the discrepancy.

Question: {question}
Answer:"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Implement both graphs: sequential `Genie -> build_rag_query(genie_output) -> retrieve -> synthesize`, and parallel `(Genie || vector_search(question)) -> merge_llm`. Keep merge prompts as similar as possible so differences attribute to orchestration, not prompt drift.

# COMMAND ----------

def _genie_call(question: str) -> dict:
    if not genie_space_id:
        return {"answer": "(no genie_space_id)", "sql": None}
    return query_genie(genie_space_id, question)


def _rag_call(query: str) -> list[str]:
    rows = vs_search(PROTOCOL_VS_INDEX, query, VS_COLUMNS, num_results=TOP_K)
    return [r.get("rationale_text", "") for r in rows]


def _merge(genie_answer: str, chunks: list[str], question: str, genie_sql: str | None) -> BenchmarkPrediction:
    prompt = MERGE_PROMPT.format(genie_answer=genie_answer, rag_context=format_chunks(chunks), question=question)
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=prompt)])
    return BenchmarkPrediction(
        answer=resp.content if isinstance(resp.content, str) else str(resp.content),
        retrieved_context=chunks,
        sql_generated=genie_sql,
    )


def _sequential(question: str) -> BenchmarkPrediction:
    """Genie first, then RAG conditioned on Genie output."""
    genie_out = _genie_call(question)
    refined_query = f"{question} (trial context: {genie_out['answer'][:300]})"
    chunks = _rag_call(refined_query)
    return _merge(genie_out["answer"], chunks, question, genie_out.get("sql"))


def _parallel(question: str) -> BenchmarkPrediction:
    """Genie and RAG in parallel, then merge."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        genie_future = pool.submit(_genie_call, question)
        rag_future = pool.submit(_rag_call, question)
    genie_out = genie_future.result()
    chunks = rag_future.result()
    return _merge(genie_out["answer"], chunks, question, genie_out.get("sql"))


predict_sequential = make_predict_fn(_sequential, "R05_seq")
predict_parallel = make_predict_fn(_parallel, "R05_par")

# default predict_fn uses parallel
predict_fn = make_predict_fn(_parallel, "R05")

demo_q = "How many Phase III NSCLC trials are recruiting, and what inclusion criteria do they share?"
t0 = time.perf_counter()
seq_out = predict_sequential(demo_q)
seq_ms = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
par_out = predict_parallel(demo_q)
par_ms = (time.perf_counter() - t0) * 1000

print(f"Sequential: {seq_ms:.0f}ms | Parallel: {par_ms:.0f}ms")
print("--- Sequential answer ---")
print(seq_out["answer"][:800])
print("\n--- Parallel answer ---")
print(par_out["answer"][:800])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Parallel may retrieve generic protocol chunks before you know which NCT IDs matter--hurting Correctness. Sequential may add 5-20s Genie latency *before* RAG starts--hurting p95 user experience.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC Pick a question where the best RAG query is *not* the raw user question--e.g. "Compare inclusion criteria for the trials Genie listed with the highest enrollment." Parallel RAG using only the original question often misses the right trials; sequential wins by threading Genie's list into retrieval.

# COMMAND ----------

dep_q = "Compare inclusion criteria for the trials with the highest enrollment in Phase III oncology."
t0 = time.perf_counter()
seq_fail = predict_sequential(dep_q)
seq_t = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
par_fail = predict_parallel(dep_q)
par_t = (time.perf_counter() - t0) * 1000

print(f"Sequential: {seq_t:.0f}ms | Parallel: {par_t:.0f}ms")
print("=== Sequential (should be more relevant) ===")
print(seq_fail["answer"][:800])
print("\n=== Parallel (may miss relevant trials) ===")
print(par_fail["answer"][:800])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC This is the clearest **latency vs. quality** tradeoff: parallel optimizes the clock, sequential optimizes the retrieval state. Product choice should depend on question mix, not dogma.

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

import mlflow, time
from langchain_core.messages import HumanMessage, SystemMessage
from concurrent.futures import ThreadPoolExecutor

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
genie_space_id = dbutils.widgets.get("genie_space_id").strip()
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]
TOP_K = 5
llm = get_llm()

MERGE_PROMPT = """Synthesize two retrieval sources for a clinical trial question.
Structured (Genie): {genie_answer}
Protocol narrative (RAG): {rag_context}
Prefer SQL-backed numbers for counts; prefer protocol text for criteria/rationale.
Question: {question}
Answer:"""


def _genie_call(q):
    if not genie_space_id:
        return {"answer": "(no genie)", "sql": None}
    return query_genie(genie_space_id, q)


def _rag_call(q):
    return [r.get("rationale_text", "") for r in vs_search(PROTOCOL_VS_INDEX, q, VS_COLUMNS, num_results=TOP_K)]


def _parallel(question: str) -> BenchmarkPrediction:
    with ThreadPoolExecutor(max_workers=2) as pool:
        gf = pool.submit(_genie_call, question)
        rf = pool.submit(_rag_call, question)
    g = gf.result()
    chunks = rf.result()
    prompt = MERGE_PROMPT.format(genie_answer=g["answer"], rag_context=format_chunks(chunks), question=question)
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=prompt)])
    return BenchmarkPrediction(answer=resp.content if isinstance(resp.content, str) else str(resp.content), retrieved_context=chunks, sql_generated=g.get("sql"))


predict_fn = make_predict_fn(_parallel, "R05")

eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/R05_parallel_vs_sequential")
with mlflow.start_run(run_name="R05_parallel"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("R05"))
display(results.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Expect parallel points left (faster) with more variance in Correctness; sequential points right with higher Correctness on ID-conditioned questions. The "frontier" illustrates when to default to parallel fan-out vs. deliberate chaining.
