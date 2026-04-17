# Databricks notebook source
# MAGIC %md
# MAGIC # R-02: Simple RAG
# MAGIC
# MAGIC Embed the user question, run similarity search against **`vs_protocols_dense`** (protocol amendment rationale chunks in `{catalog}.{schema}`), and stuff the top-k chunks into the prompt for a single completion. This is the baseline semantic retrieval path on unstructured protocol narrative.
# MAGIC
# MAGIC **Teaching Point:** Dense retrieval is strong for "what does the protocol say?" but weak when the answer lives in structured joins, exact numeric filters, or eligibility logic spread across tables—not in the chunked text.
# MAGIC
# MAGIC **Eval Focus:** RetrievalGroundedness, RetrievalRelevance, Correctness.

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-vectorsearch databricks-langchain mlflow langgraph langchain-core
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
# MAGIC Simple RAG assumes the answer is *somewhere in the chunks* and that embedding similarity aligns with user intent. For clinical protocols, that holds for inclusion criteria prose and endpoint descriptions; it breaks when users ask for counts, specific NCT IDs across tables, or comparisons that need SQL-shaped reasoning.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]
TOP_K = 5


def row_to_chunk_text(row: dict) -> str:
    aid, tid, txt = row.get("amendment_id"), row.get("trial_id"), row.get("rationale_text") or ""
    return f"[amendment_id={aid} trial_id={tid}]\n{txt}"


def retrieve_amendment_chunks(question: str, k: int = TOP_K) -> list[dict]:
    return vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=k)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Embed the question → Vector Search `similarity_search` on the protocol amendments index → concatenate top-k rationale texts → single LLM call with "answer only from context" instructions.

# COMMAND ----------

from langchain_core.messages import HumanMessage, SystemMessage

_llm = get_llm()


def _simple_rag_approach(question: str) -> BenchmarkPrediction:
    rows = retrieve_amendment_chunks(question, k=TOP_K)
    chunk_strs = [row_to_chunk_text(r) for r in rows]
    context = format_chunks(chunk_strs)
    user_msg = f"Context:\n{context}\n\nQuestion:\n{question}"
    resp = _llm.invoke(
        [SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=user_msg)]
    )
    answer = getattr(resp, "content", None) or str(resp)
    meta = getattr(resp, "response_metadata", {}) or {}
    usage = meta.get("token_usage") or meta.get("usage") or {}
    tokens = int(usage.get("total_tokens") or usage.get("total_token_count") or 0)
    return BenchmarkPrediction(
        answer=answer,
        retrieved_context=chunk_strs or None,
        token_count=tokens,
    )


predict_fn = make_predict_fn(_simple_rag_approach, "R02")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Check whether retrieved chunks actually contain the *numbers* the user asked for. RAG often returns the right *section* but wrong trial or outdated amendment—RetrievalRelevance can look good while Correctness fails.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC **A)** A deliberately **out-of-domain** question still returns top-k protocol chunks (irrelevant retrieval). **B)** A **structured COUNT** over `trials` needs SQL; dense retrieval may surface Phase II prose but not the authoritative aggregate.

# COMMAND ----------

OOD_QUESTION = (
    "What Kubernetes Helm values best tune JVM garbage collection for a low-latency cryptocurrency exchange?"
)
_ood = predict_fn(OOD_QUESTION)
print("=== Failure A: out-of-domain / ambiguous (retrieval still returns protocol chunks) ===")
print(_ood.get("answer", _ood))
print("\n--- Top retrieved chunks (typically irrelevant to the question) ---")
for i, c in enumerate((_ood.get("retrieved_context") or [])[:3], 1):
    tail = (c[:320] + "...") if len(c) > 320 else c
    print(f"[{i}] {tail}")

STRUCTURED_COUNT_QUESTION = (
    "How many open Phase II trials in trials have primary completion before 2026?"
)
_cnt = predict_fn(STRUCTURED_COUNT_QUESTION)
print("\n=== Failure B: structured aggregate (RAG vs SQL ground truth) ===")
print(_cnt.get("answer", _cnt))

_sql = """
SELECT COUNT(*) AS open_phase2_before_2026
FROM trials
WHERE phase LIKE '%II%'
  AND LOWER(COALESCE(status, '')) IN ('recruiting', 'active not recruiting', 'enrolling by invitation', 'open')
  AND primary_completion_date < DATE '2026-01-01'
"""
try:
    gold_rows = execute_read_sql(_sql.strip(), catalog, schema)
    print("\n--- Gold SQL count (Unity Catalog) ---")
    print(gold_rows)
except Exception as e:
    print(f"\n--- Gold SQL skipped ({e!s}) — align column names with your `trials` table ---")

print("\n--- Retrieved snippets for the COUNT question (often wrong modality) ---")
for i, c in enumerate((_cnt.get("retrieved_context") or [])[:2], 1):
    tail = (c[:320] + "...") if len(c) > 320 else c
    print(f"[{i}] {tail}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC The model may *sound* grounded (citing protocol snippets) while being numerically wrong—classic failure of retrieval modality mismatch. That's the cue to add Genie, UC functions, or hybrid fusion (see R-04).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 4: Evaluation Run
# MAGIC
# MAGIC Run `mlflow.genai.evaluate()` with the shared scorer set and log results.
# MAGIC
# MAGIC **`E01_scorer_definitions`** starts with `%pip` + `restartPython()`. If the kernel restarts, run **this notebook** from the **widget** cell through **Part 2**, then run the **`%run` E01** cell and the **evaluate** cell below (skip the top `%pip` cell if packages are already installed).

# COMMAND ----------

# MAGIC %run ../evals/E01_scorer_definitions

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import mlflow
from langchain_core.messages import HumanMessage, SystemMessage

from mlflow.genai.scorers import (
    Correctness,
    RelevanceToQuery,
    RetrievalGroundedness,
    RetrievalRelevance,
    Safety,
)

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"
VS_COLUMNS = ["amendment_id", "trial_id", "rationale_text"]
TOP_K = 5


def row_to_chunk_text(row: dict) -> str:
    aid, tid, txt = row.get("amendment_id"), row.get("trial_id"), row.get("rationale_text") or ""
    return f"[amendment_id={aid} trial_id={tid}]\n{txt}"


def retrieve_amendment_chunks(question: str, k: int = TOP_K) -> list[dict]:
    return vs_search(PROTOCOL_VS_INDEX, question, VS_COLUMNS, num_results=k)


_llm = get_llm()


def _simple_rag_approach(question: str) -> BenchmarkPrediction:
    rows = retrieve_amendment_chunks(question, k=TOP_K)
    chunk_strs = [row_to_chunk_text(r) for r in rows]
    context = format_chunks(chunk_strs)
    user_msg = f"Context:\n{context}\n\nQuestion:\n{question}"
    resp = _llm.invoke(
        [SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=user_msg)]
    )
    answer = getattr(resp, "content", None) or str(resp)
    meta = getattr(resp, "response_metadata", {}) or {}
    usage = meta.get("token_usage") or meta.get("usage") or {}
    tokens = int(usage.get("total_tokens") or usage.get("total_token_count") or 0)
    return BenchmarkPrediction(
        answer=answer,
        retrieved_context=chunk_strs or None,
        token_count=tokens,
    )


predict_fn = make_predict_fn(_simple_rag_approach, "R02")

try:
    scorers = get_scorers("R02")
except NameError:
    scorers = [
        Correctness(),
        RelevanceToQuery(),
        Safety(),
        RetrievalGroundedness(),
        RetrievalRelevance(),
    ]

raw_rows = load_eval_dataset(catalog, schema)
eval_data = []
for row in raw_rows:
    q = row.get("question") or row.get("query")
    if not q:
        continue
    rec: dict = {"inputs": {"question": q}}
    facts = row.get("expected_facts")
    if facts is not None:
        if isinstance(facts, str):
            facts = [facts]
        rec["expectations"] = {"expected_facts": list(facts)}
    eval_data.append(rec)

ensure_mlflow_request_ids(eval_data)

if not eval_data:
    raise ValueError("eval_dataset_v1 returned no rows with a `question` field.")

mlflow.set_experiment("/Shared/agentbench/R02_simple_rag")

with mlflow.start_run(run_name="R02_simple_rag_eval"):
    mlflow.log_params(
        {
            "approach_id": "R02",
            "vs_index": PROTOCOL_VS_INDEX,
            "top_k": TOP_K,
            "eval_rows": len(eval_data),
        }
    )
    results = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=predict_fn,
        scorers=scorers,
    )

metrics = getattr(results, "metrics", results)
display(metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Expect strong scores on narrative protocol Q&A and weaker scores on structured aggregates. Keep those subsets separate in reports—otherwise averages hide the modality gap.
