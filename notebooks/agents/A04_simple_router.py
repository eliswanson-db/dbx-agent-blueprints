# Databricks notebook source
# MAGIC %md
# MAGIC # A-04: Simple Router Agent
# MAGIC
# MAGIC A lightweight **classification -> route -> answer** pipeline with no loops or replanning. The LLM classifies the question as structured, unstructured, or hybrid, then routes to Genie (SQL), RAG (protocol text), or both with a merge step. Fastest possible agent architecture.
# MAGIC
# MAGIC **Teaching Point:** Not every question needs an agent loop. A single-hop router with explicit routes is cheaper, faster, and easier to debug than a multi-turn ReAct chain--but it cannot recover from a wrong classification or incomplete first pass.
# MAGIC
# MAGIC **Eval Focus:** Classification accuracy (does the router pick the right modality?), end-to-end Correctness, and latency vs. multi-step agents.

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk databricks-langchain databricks-vectorsearch mlflow langchain-core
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
# MAGIC Routers are the simplest agentic pattern: one classification call, then one deterministic branch. The quality ceiling is set by the classifier and by whether your routes cover the question space. Uncovered categories silently fall through to the default branch.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

from langchain_core.messages import HumanMessage, SystemMessage

llm = get_llm()
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]

CLASSIFY_PROMPT = """Classify this clinical trial question into exactly one category:
- "structured": needs counts, aggregates, specific trial data from tables
- "unstructured": needs protocol text, rationale, inclusion criteria narrative
- "hybrid": needs both structured data and narrative context

Question: {question}
Category (one word):"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC 1. Classify the question with a single LLM call
# MAGIC 2. Route: structured -> Genie, unstructured -> RAG, hybrid -> both + merge
# MAGIC 3. Return answer with route metadata for analysis

# COMMAND ----------

def _classify(question: str) -> str:
    resp = llm.invoke(CLASSIFY_PROMPT.format(question=question))
    cat = resp.content.strip().lower().split()[0].strip("'\"")
    return cat if cat in ("structured", "unstructured", "hybrid") else "hybrid"


def _rag_answer(question: str) -> tuple[str, list[str]]:
    rows = vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=5)
    chunks = [r.get("rationale_text", "") for r in rows]
    resp = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT_CLINICAL),
        HumanMessage(content=f"Context:\n{format_chunks(chunks)}\n\nQuestion: {question}\nAnswer:"),
    ])
    return resp.content if isinstance(resp.content, str) else str(resp.content), chunks


def _approach(question: str) -> BenchmarkPrediction:
    route = _classify(question)

    if route == "structured":
        if genie_space_id:
            genie_out = query_genie(genie_space_id, question)
            return BenchmarkPrediction(
                answer=genie_out.get("answer", "(empty)"),
                sql_generated=genie_out.get("sql"),
                tool_calls=[{"function": "genie", "route": route}],
            )
        answer, chunks = _rag_answer(question)
        return BenchmarkPrediction(answer=f"(Genie unavailable, fell back to RAG) {answer}", retrieved_context=chunks)

    elif route == "unstructured":
        answer, chunks = _rag_answer(question)
        return BenchmarkPrediction(answer=answer, retrieved_context=chunks, tool_calls=[{"function": "rag", "route": route}])

    else:  # hybrid
        rag_answer, chunks = _rag_answer(question)
        genie_answer = ""
        genie_sql = None
        if genie_space_id:
            genie_out = query_genie(genie_space_id, question)
            genie_answer = genie_out.get("answer", "")
            genie_sql = genie_out.get("sql")
        merge_resp = llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT_CLINICAL),
            HumanMessage(content=f"Structured: {genie_answer}\nNarrative: {rag_answer}\n\nQuestion: {question}\nMerged answer:"),
        ])
        return BenchmarkPrediction(
            answer=merge_resp.content if isinstance(merge_resp.content, str) else str(merge_resp.content),
            retrieved_context=chunks,
            sql_generated=genie_sql,
            tool_calls=[{"function": "hybrid", "route": route}],
        )


predict_fn = make_predict_fn(_approach, "A04")

for q in [
    "How many Phase III trials are recruiting?",
    "What dose modification guidance exists for peripheral neuropathy?",
    "How many trials have safety-related amendments, and what do they say?",
]:
    out = predict_fn(q)
    route = (out.get("tool_calls") or [{}])[0].get("route", "?")
    print(f"[{route}] {q[:60]}... -> {out['answer'][:200]}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Check classification accuracy by examining the `route` field in tool_calls. Misrouting a structured question to RAG (or vice versa) is the primary error mode--and it's a single-point failure with no recovery.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC Ask a question that straddles categories: e.g. "What percentage of Phase III trials had protocol amendments mentioning dose reduction?" The structured part (percentage, count) and the unstructured part (amendment text) may be misclassified as one or the other.

# COMMAND ----------

ambiguous_q = "What percentage of Phase III trials had protocol amendments mentioning dose reduction?"
out = predict_fn(ambiguous_q)
route = (out.get("tool_calls") or [{}])[0].get("route", "?")
print(f"Route chosen: {route}")
print(f"Answer: {out['answer'][:800]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC The router has **no recovery path**: if it picks "structured" but the answer needs protocol text, the user gets an incomplete response. Compare with A01/A02 which can adaptively call more tools.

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
llm = get_llm()

CLASSIFY_PROMPT = """Classify: "structured", "unstructured", or "hybrid".
Question: {question}
Category:"""


def _classify(q):
    r = llm.invoke(CLASSIFY_PROMPT.format(question=q))
    c = r.content.strip().lower().split()[0].strip("'\"")
    return c if c in ("structured", "unstructured", "hybrid") else "hybrid"


def _rag_answer(q):
    rows = vs_search(PROTOCOL_VS_INDEX, q, VS_COLUMNS, num_results=5)
    chunks = [r.get("rationale_text", "") for r in rows]
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=f"Context:\n{format_chunks(chunks)}\nQuestion: {q}\nAnswer:")])
    return (resp.content if isinstance(resp.content, str) else str(resp.content)), chunks


def _approach(question):
    route = _classify(question)
    if route == "structured" and genie_space_id:
        g = query_genie(genie_space_id, question)
        return BenchmarkPrediction(answer=g.get("answer", ""), sql_generated=g.get("sql"), tool_calls=[{"route": route}])
    elif route == "unstructured":
        a, c = _rag_answer(question)
        return BenchmarkPrediction(answer=a, retrieved_context=c, tool_calls=[{"route": route}])
    else:
        a, c = _rag_answer(question)
        ga = ""
        if genie_space_id:
            ga = query_genie(genie_space_id, question).get("answer", "")
        m = llm.invoke(f"Structured: {ga}\nNarrative: {a}\nQuestion: {question}\nAnswer:")
        return BenchmarkPrediction(answer=m.content if isinstance(m.content, str) else str(m.content), retrieved_context=c, tool_calls=[{"route": route}])


predict_fn = make_predict_fn(_approach, "A04")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/A04_simple_router")
with mlflow.start_run(run_name="A04_simple_router"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("A04"))
display(results.metrics)
