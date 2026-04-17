# Databricks notebook source
# MAGIC %md
# MAGIC # R-01: Prompt Stuffing
# MAGIC
# MAGIC Dump all matching trial rows (or a wide projection of the cohort) straight into the model context—no retrieval ranking, no chunking strategy, just structured data injection. This is the fastest way to "answer from the table" when the cohort is tiny.
# MAGIC
# MAGIC **Teaching Point:** Token cost explodes linearly (or worse) with cohort size; you hit context-window ceilings and often see degraded reasoning on very long contexts. Works on small cohorts; falls apart at scale.
# MAGIC
# MAGIC **Eval Focus:** Correctness vs. cost (tokens per query)—track whether answers stay right as you add rows.

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk mlflow databricks-langchain langchain-core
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
# MAGIC Prompt stuffing trades retrieval complexity for brute-force completeness: if every relevant row is in the window, the model can theoretically cite anything. The tradeoff is predictable billing (tokens ∝ rows × columns), latency, and the "lost in the middle" / attention dilution effects that show up once context gets long.

# COMMAND ----------

# MAGIC %run ../helpers/common

TRIALS = f"`{catalog}`.`{schema}`.trials"

SQL_SMALL_COHORT = f"""
SELECT *
FROM {TRIALS}
WHERE phase = 'Phase III' AND indication = 'NSCLC'
"""

MAX_SAFE_ROWS = 50
print(f"{TRIALS} — narrow filter SQL ready; guideline max rows for stuffing: {MAX_SAFE_ROWS}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Run a SQL `SELECT` over the clinical-trials table for the filtered cohort, render rows as markdown or CSV text, and pass that blob as a single user message prefix before the question. No embeddings, no index—just `spark.sql` → string → chat completion.

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

from langchain_core.messages import HumanMessage, SystemMessage

llm = get_llm()


def _stuff_and_answer(sql: str, question: str, max_chars: int = 80_000) -> tuple[str, str, list[str], str, int]:
    rows = execute_read_sql(sql, catalog, schema)
    ctx = format_rows_as_text(rows, max_chars=max_chars)
    user = f"Context (trial rows):\n{ctx}\n\nQuestion:\n{question}"
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=user)])
    answer = resp.content if isinstance(resp.content, str) else str(resp.content)
    meta = getattr(resp, "response_metadata", None) or {}
    usage = meta.get("token_usage") or {}
    tokens = int(usage.get("total_tokens") or (len(SYSTEM_PROMPT_CLINICAL) + len(user) + len(answer)) // 4)
    return answer, ctx, [ctx], sql, tokens


def _approach(question: str) -> BenchmarkPrediction:
    answer, ctx, rctx, sql, tokens = _stuff_and_answer(SQL_SMALL_COHORT, question)
    return BenchmarkPrediction(
        answer=answer,
        retrieved_context=rctx,
        token_count=tokens,
        sql_generated=sql,
    )


predict_fn = make_predict_fn(_approach, "R01")

_demo_q = "Summarize the Phase III NSCLC trials in the context: how many distinct trials, and what statuses appear?"
_demo = _approach(_demo_q)
print("rows (small filter):", len(execute_read_sql(SQL_SMALL_COHORT, catalog, schema)))
print("token_count:", _demo.token_count)
print(_demo.answer[:2000])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Compare **tokens stuffed** to **answer quality** on the same question as you widen the filter. You should see cost climb immediately while correctness may plateau early—then drift—as the model struggles to attend across hundreds of rows.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC Ask a question that requires *all* Phase III oncology trials site-wide, or a join across a large fact table—anything that forces tens of thousands of tokens of tabular text. The approach breaks because the context cannot fit, or fits but the model omits rare matching rows buried in the middle.

# COMMAND ----------

SQL_LARGE_COHORT = f"""
SELECT *
FROM {TRIALS}
WHERE phase = 'Phase III'
"""

rows_large = execute_read_sql(SQL_LARGE_COHORT, catalog, schema)
print("rows (Phase III only):", len(rows_large))

_failure_q = (
    "From the context table only: how many trial rows are shown, and does the table appear complete? "
    "If any truncation marker is present, say so and avoid claiming you saw all trials."
)
_ans_small, ctx_small, _, _, tok_small = _stuff_and_answer(SQL_SMALL_COHORT, _failure_q, max_chars=80_000)
_ans_large, ctx_large, _, _, tok_large = _stuff_and_answer(SQL_LARGE_COHORT, _failure_q, max_chars=8_000)

print("small-cohort context chars:", len(ctx_small), "tokens (approx):", tok_small)
print("large-cohort context chars (truncated):", len(ctx_large), "tokens (approx):", tok_large)
print("truncated?", "(truncated)" in ctx_large or "| ... (truncated)" in ctx_large)
print("--- answer (small filter) ---\n", _ans_small[:1500])
print("--- answer (large + tight max_chars) ---\n", _ans_large[:1500])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Failure is often silent: the model answers confidently from a partial slice. That teaches why production systems need **explicit token budgets**, row caps, or retrieval instead of blind stuffing.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 4: Evaluation Run
# MAGIC
# MAGIC Run `mlflow.genai.evaluate()` with the shared scorer set and log results.

# COMMAND ----------

import mlflow
from mlflow.genai.scorers import Correctness, RelevanceToQuery, Safety


def get_scorers(approach_id: str):
    if approach_id != "R01":
        raise ValueError(approach_id)
    return [Correctness(), RelevanceToQuery(), Safety()]


raw_eval = load_eval_dataset(catalog, schema)
eval_data = []
for row in raw_eval:
    q = row.get("question") or row.get("query")
    facts = row.get("expected_facts") or []
    gold = "; ".join(facts) if isinstance(facts, list) else str(facts)
    if not q or not gold:
        continue
    eval_data.append(
        {"inputs": {"question": q}, "expectations": {"expected_response": gold}}
    )

ensure_mlflow_request_ids(eval_data)

assert eval_data, "eval_dataset_v1 returned no rows with question and expected_facts"

with mlflow.start_run(run_name="R01_prompt_stuffing"):
    results = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=predict_fn,
        scorers=get_scorers("R01"),
    )

print(results.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Expect a Pareto curve: small-cohort queries score high on Correctness with moderate cost; large-cohort queries show spiking tokens and flat or falling Correctness. Use this notebook to justify retrieval or SQL tools before scaling cohort size.
