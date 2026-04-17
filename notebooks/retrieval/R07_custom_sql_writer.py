# Databricks notebook source
# MAGIC %md
# MAGIC # R-07: Custom SQL Writer
# MAGIC
# MAGIC Let the LLM author arbitrary read-only SQL against Unity Catalog tables, execute it through the Databricks SQL connector or SQL warehouse, and feed row results (or aggregates) back for natural-language answering.
# MAGIC
# MAGIC **Teaching Point:** Maximum flexibility mirrors maximum risk--SQL quality, injection-ish patterns, and accidental heavy scans. Compare against Genie for faithfulness; layer validation (allowlist tables, `SELECT` only, row limits) before any demo in shared workspaces.
# MAGIC
# MAGIC **Eval Focus:** SQL correctness vs. reference queries; safety (no writes, no DDL/DML), cost guards.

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
# MAGIC Custom SQL writers are the escape hatch when neither RAG chunks nor fixed functions encode the question. You accept nondeterminism in exchange for expressive power--then invest in static checks (parser allowlist), limits (`LIMIT`), and governance (warehouse RBAC) so "flexible" does not mean "destructive."

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

from langchain_core.messages import HumanMessage, SystemMessage

llm = get_llm()

ALLOWED_TABLES = ["trials", "patients", "adverse_events", "lab_results", "site_performance", "protocol_amendments"]

SCHEMA_HINT = """Available tables in {catalog}.{schema}:
- trials (trial_id, title, phase, indication, status, sponsor, start_date, primary_completion_date, enrollment_target)
- patients (patient_id, trial_id, age, sex, arm, enrolled_date, status)
- adverse_events (ae_id, patient_id, trial_id, soc, preferred_term, grade, serious, onset_date)
- lab_results (lab_id, patient_id, trial_id, test_name, value, unit, reference_low, reference_high, collection_date)
- site_performance (site_id, trial_id, site_name, country, patients_enrolled, patients_screened, screen_fail_rate)
- protocol_amendments (amendment_id, trial_id, amendment_number, amendment_type, rationale_text, effective_date)"""

SQL_GEN_PROMPT = """{schema_hint}

Write a single read-only SQL SELECT to answer the question. Include LIMIT 500 unless the user asks for an exact count.
Return ONLY the SQL, no explanation.

Question: {question}
SQL:"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Prompt the model to emit a single SQL statement -> run `validate_sql()` -> execute via `databricks-sql-connector` or SDK statement execution API -> summarize rows with a second LLM call or template.

# COMMAND ----------

import re


def _validate_sql(sql: str) -> str:
    """Basic safety: only SELECT, no writes. Returns cleaned SQL."""
    sql = sql.strip().rstrip(";")
    if not sql.upper().startswith("SELECT"):
        raise ValueError(f"Only SELECT statements allowed, got: {sql[:40]}...")
    blocked = {"INSERT", "UPDATE", "DELETE", "DROP", "CREATE", "ALTER", "TRUNCATE", "MERGE"}
    tokens = set(re.findall(r'\b[A-Z]+\b', sql.upper()))
    violations = tokens & blocked
    if violations:
        raise ValueError(f"Blocked keywords: {violations}")
    return sql


def _approach(question: str) -> BenchmarkPrediction:
    schema_hint = SCHEMA_HINT.format(catalog=catalog, schema=schema)
    prompt = SQL_GEN_PROMPT.format(schema_hint=schema_hint, question=question)
    resp = llm.invoke([HumanMessage(content=prompt)])
    raw_sql = resp.content if isinstance(resp.content, str) else str(resp.content)
    raw_sql = raw_sql.strip().strip("```").strip("sql\n").strip()

    try:
        clean_sql = _validate_sql(raw_sql)
        rows = execute_read_sql(clean_sql, catalog, schema)
        result_text = format_rows_as_text(rows, max_chars=8_000)
    except ValueError as e:
        return BenchmarkPrediction(answer=f"SQL validation failed: {e}", sql_generated=raw_sql)

    answer_prompt = f"SQL result:\n{result_text}\n\nQuestion: {question}\nProvide a concise answer based on the data."
    final = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=answer_prompt)])
    answer = final.content if isinstance(final.content, str) else str(final.content)

    return BenchmarkPrediction(answer=answer, sql_generated=clean_sql)


predict_fn = make_predict_fn(_approach, "R07")

demo = predict_fn("How many Phase III trials are currently recruiting?")
print(demo.get("sql_generated", ""))
print(demo["answer"][:1000])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Side-by-side with Genie on the same prompts: custom writers often match on simple filters but diverge on implicit date semantics and trial status enums--measure **semantic SQL equivalence**, not string match.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC Encourage a risky pattern: e.g. missing `LIMIT` on a wide scan, or a plausible-but-wrong join key across trial and site tables. Show how validation blocks writes and how cost explodes without row caps--even on "read only" queries.

# COMMAND ----------

print("=== Blocked write attempt ===")
try:
    _validate_sql("DROP TABLE trials")
except ValueError as e:
    print(f"Blocked: {e}")

print("\n=== Wrong join question ===")
wrong_join_q = "Delete all adverse events for cancelled trials"
result = predict_fn(wrong_join_q)
print(result.get("answer", "")[:800])
print("SQL:", result.get("sql_generated", "(blocked)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC The teaching artifact is **defense in depth**: LLM-generated SQL should never be the only gate. Pair with warehouse permissions, query tags, and automated SQL linting for production paths.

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

import mlflow, re
from langchain_core.messages import HumanMessage, SystemMessage

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
llm = get_llm()

SCHEMA_HINT = """Available tables in {catalog}.{schema}:
- trials (trial_id, title, phase, indication, status, sponsor, start_date, primary_completion_date, enrollment_target)
- patients (patient_id, trial_id, age, sex, arm, enrolled_date, status)
- adverse_events (ae_id, patient_id, trial_id, soc, preferred_term, grade, serious, onset_date)
- lab_results (lab_id, patient_id, trial_id, test_name, value, unit, reference_low, reference_high, collection_date)
- site_performance (site_id, trial_id, site_name, country, patients_enrolled, patients_screened, screen_fail_rate)
- protocol_amendments (amendment_id, trial_id, amendment_number, amendment_type, rationale_text, effective_date)"""

SQL_GEN_PROMPT = """{schema_hint}
Write a single read-only SQL SELECT to answer the question. Include LIMIT 500 unless the user asks for an exact count.
Return ONLY the SQL, no explanation.
Question: {question}
SQL:"""


def _validate_sql(sql):
    sql = sql.strip().rstrip(";")
    if not sql.upper().startswith("SELECT"):
        raise ValueError(f"Only SELECT allowed")
    blocked = {"INSERT", "UPDATE", "DELETE", "DROP", "CREATE", "ALTER", "TRUNCATE", "MERGE"}
    if set(re.findall(r'\b[A-Z]+\b', sql.upper())) & blocked:
        raise ValueError("Blocked keyword")
    return sql


def _approach(question: str) -> BenchmarkPrediction:
    prompt = SQL_GEN_PROMPT.format(schema_hint=SCHEMA_HINT.format(catalog=catalog, schema=schema), question=question)
    resp = llm.invoke([HumanMessage(content=prompt)])
    raw_sql = (resp.content if isinstance(resp.content, str) else str(resp.content)).strip().strip("```").strip("sql\n").strip()
    try:
        clean_sql = _validate_sql(raw_sql)
        rows = execute_read_sql(clean_sql, catalog, schema)
        result_text = format_rows_as_text(rows, max_chars=8_000)
    except ValueError as e:
        return BenchmarkPrediction(answer=f"SQL validation failed: {e}", sql_generated=raw_sql)
    final = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=f"SQL result:\n{result_text}\nQuestion: {question}\nAnswer:")])
    return BenchmarkPrediction(answer=final.content if isinstance(final.content, str) else str(final.content), sql_generated=clean_sql)


predict_fn = make_predict_fn(_approach, "R07")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/R07_custom_sql_writer")
with mlflow.start_run(run_name="R07_custom_sql_writer"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("R07"))
display(results.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Expect high variance: some items solved perfectly, others with subtle analytic bugs. Use distributions--not averages--to argue for Genie or UC functions where repeatability matters more than last-mile SQL novelty.
