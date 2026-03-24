# Databricks notebook source
# MAGIC %md
# MAGIC # E-02: Full Benchmark Runner
# MAGIC
# MAGIC Runs **every benchmarked approach** (retrieval baselines, routers, ReAct, LangGraph, DSPy, MAS, etc.) against the **shared evaluation dataset** with the **shared scorer suite** from E-01. Persists per-approach, per-example results into the **`benchmark_results`** Delta table for downstream dashboards and Pareto analysis (E-03).
# MAGIC
# MAGIC **Teaching Point:** **Batch eval discipline** beats ad-hoc notebook scores: fixed dataset, fixed scorers, logged run lineage. Without a table contract, "which agent won?" becomes unanswerable after two sprints.
# MAGIC
# MAGIC **Eval Focus:** Throughput, failure rate, mean/median scores per scorer, cost proxies, and run reproducibility (git SHA, package versions).

# COMMAND ----------

# MAGIC %pip install -U -qqqq mlflow databricks-sdk
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("approaches", "", "Comma-separated approach short_ids (blank = all)")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
approaches_filter = [a.strip() for a in dbutils.widgets.get("approaches").split(",") if a.strip()]

BENCHMARK_TABLE = f"{catalog}.evals.benchmark_results"

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

# MAGIC %run ../evals/E01_scorer_definitions

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1: Conceptual Framing
# MAGIC
# MAGIC **Pipeline.** Load eval dataset (Delta or MLflow dataset URI) -> for each `approach_fn`, run `mlflow.genai.evaluate` inside a named run -> flatten outputs (example id, scores, latency, tokens) -> append to `benchmark_results` with columns: `run_id`, `approach_name`, `example_id`, `created_at`, scorer columns, `error`, `trace_id`.
# MAGIC
# MAGIC **Idempotency.** Use `approach_name + dataset_version + git_sha` as a logical key so you can skip or overwrite prior batches intentionally.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC `run_approach_benchmark` wraps a single approach's predict_fn with `mlflow.genai.evaluate()`, logs config, and returns structured results. The `_build_predict_fn` helper constructs a predict function that queries a model serving endpoint.

# COMMAND ----------

import time
import hashlib
import mlflow
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()


def _build_predict_fn(endpoint_name: str, approach_id: str):
    """Build a predict_fn that queries a serving endpoint and returns BenchmarkPrediction."""
    def _approach(question: str) -> BenchmarkPrediction:
        t0 = time.perf_counter()
        resp = w.serving_endpoints.query(
            name=endpoint_name,
            messages=[{"role": "user", "content": question}],
        )
        latency = (time.perf_counter() - t0) * 1000
        answer = ""
        if hasattr(resp, "choices") and resp.choices:
            answer = resp.choices[0].message.content
        tokens = getattr(resp, "usage", None)
        token_count = (tokens.total_tokens if tokens else 0) if tokens else 0
        return BenchmarkPrediction(
            answer=answer, latency_ms=latency, token_count=token_count,
        )
    return make_predict_fn(_approach, approach_id)


def run_approach_benchmark(approach_fn, approach_name, dataset, scorers=None):
    """Run mlflow.genai.evaluate for a single approach and return results + run_id."""
    with mlflow.start_run(run_name=f"benchmark_{approach_name}", nested=True) as run:
        mlflow.log_param("approach_name", approach_name)
        mlflow.log_param("catalog", catalog)
        mlflow.log_param("schema", schema)
        mlflow.log_param("num_examples", len(dataset))
        results = mlflow.genai.evaluate(
            data=dataset, predict_fn=approach_fn, scorers=scorers or [],
        )
        return results, run.info.run_id


def flatten_results(results, approach_name, run_id, eval_rows):
    """Convert mlflow.genai.evaluate results into flat rows for Delta INSERT."""
    flat = []
    for metric_name, value in (results.metrics or {}).items():
        flat.append({
            "approach": approach_name,
            "tier": "all",
            "scorer": metric_name,
            "score": float(value) if value is not None else 0.0,
            "run_id": run_id,
        })
    return flat


def write_results_to_delta(rows: list[dict]):
    """Append result rows to the benchmark_results Delta table."""
    if not rows:
        return
    values = []
    for r in rows:
        a = r["approach"].replace("'", "''")
        t = r["tier"].replace("'", "''")
        s = r["scorer"].replace("'", "''")
        values.append(f"('{a}', '{t}', '{s}', {r['score']}, '{r['run_id']}')")
    sql = f"INSERT INTO {BENCHMARK_TABLE} (approach, tier, scorer, score, run_id) VALUES {', '.join(values)}"
    spark.sql(sql)

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Expert insight: **`predict_fn` must be stable.** Silent closure over global config (wrong catalog, wrong endpoint) is the #1 source of "green eval, broken prod." Log **effective config** (catalog, schema, model name) as run params inside each `approach_fn` invocation. Also watch **cold start**: first-query latency skews Pareto plots unless you discard warmup.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC **Scenario: partial benchmark failure.** One approach throws on 10% of examples (tool timeout). If the runner swallows errors and averages only successes, dashboards show **inflated scores**. Demo wrong aggregation vs. explicit `error` rows and **null-aware** means.

# COMMAND ----------

import random

random.seed(42)
FAIL_RATE = 0.3

demo_data = [
    {"inputs": {"question": f"Demo question {i}"}, "expectations": {"expected_response": f"Answer {i}"}}
    for i in range(10)
]

def _flaky_predict(inputs: dict) -> str:
    if random.random() < FAIL_RATE:
        raise TimeoutError("Simulated tool timeout")
    return f"Valid answer for: {inputs['question']}"

successes, failures = [], []
for row in demo_data:
    try:
        answer = _flaky_predict(row["inputs"])
        successes.append(1.0)
    except TimeoutError:
        failures.append(row["inputs"]["question"])
        successes.append(None)

valid_scores = [s for s in successes if s is not None]
naive_mean = sum(valid_scores) / len(valid_scores) if valid_scores else 0
honest_mean = sum(s or 0.0 for s in successes) / len(successes)

print(f"Total examples: {len(successes)}")
print(f"Failures: {len(failures)} ({len(failures)/len(successes)*100:.0f}%)")
print(f"Naive mean (excludes errors):  {naive_mean:.2f}")
print(f"Honest mean (errors = 0):      {honest_mean:.2f}")
print(f"\nInflation from ignoring errors: {naive_mean - honest_mean:.2f}")
print("Takeaway: always write explicit error rows and use null-aware aggregation.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 4: Evaluation Run
# MAGIC
# MAGIC Execute the full loop for all registered approaches, write to `benchmark_results`, and log a summary **parent run** that records dataset hash and scorer manifest. Point readers to E-03 for analysis.

# COMMAND ----------

from backend.models.approach import APPROACHES
from backend.services.approach_registry import list_approaches

eval_rows = load_eval_dataset(catalog, schema)
eval_data = [
    {"inputs": {"question": r["question"]}, "expectations": {"expected_response": r.get("gold_answer", "")}}
    for r in eval_rows if r.get("question")
]

dataset_hash = hashlib.md5(str(sorted([r["inputs"]["question"] for r in eval_data])).encode()).hexdigest()[:12]

target_approaches = []
for key, approach in APPROACHES.items():
    if approaches_filter and approach.short_id not in approaches_filter:
        continue
    target_approaches.append((key, approach))

print(f"Eval dataset: {len(eval_data)} questions (hash: {dataset_hash})")
print(f"Approaches to benchmark: {[a.short_id for _, a in target_approaches]}")

# COMMAND ----------

mlflow.set_experiment(f"/Shared/agentbench/E02_full_benchmark")

all_results = []

with mlflow.start_run(run_name=f"E02_benchmark_{dataset_hash}") as parent_run:
    mlflow.log_param("dataset_hash", dataset_hash)
    mlflow.log_param("num_examples", len(eval_data))
    mlflow.log_param("num_approaches", len(target_approaches))
    mlflow.log_param("approach_ids", [a.short_id for _, a in target_approaches])

    try:
        import subprocess
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        mlflow.log_param("git_sha", git_sha)
    except Exception:
        pass

    mlflow.log_param("mlflow_version", mlflow.__version__)

    for i, (key, approach) in enumerate(target_approaches):
        print(f"\n[{i+1}/{len(target_approaches)}] Benchmarking {approach.short_id} ({approach.endpoint_name})...")
        predict_fn = _build_predict_fn(approach.endpoint_name, approach.short_id)
        scorers = get_scorers(approach.short_id)

        try:
            results, run_id = run_approach_benchmark(predict_fn, approach.short_id, eval_data, scorers)
            flat = flatten_results(results, approach.short_id, run_id, eval_data)
            all_results.extend(flat)
            print(f"  {approach.short_id}: {len(flat)} metric rows logged")
        except Exception as e:
            print(f"  {approach.short_id}: FAILED — {e}")
            all_results.append({
                "approach": approach.short_id, "tier": "all",
                "scorer": "error", "score": 0.0, "run_id": parent_run.info.run_id,
            })

    if all_results:
        write_results_to_delta(all_results)
        print(f"\nWrote {len(all_results)} result rows to {BENCHMARK_TABLE}")

    mlflow.log_param("total_result_rows", len(all_results))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Summary
# MAGIC
# MAGIC Review per-approach scores below, then run **E-03** to produce Pareto analysis and the Customer Guidance Matrix.

# COMMAND ----------

if all_results:
    from collections import defaultdict
    approach_scores = defaultdict(list)
    for r in all_results:
        if r["scorer"] != "error":
            approach_scores[r["approach"]].append(r["score"])
    print(f"{'Approach':<12} {'Mean Score':>10} {'N Metrics':>10}")
    print("-" * 34)
    for approach, scores in sorted(approach_scores.items()):
        mean = sum(scores) / len(scores) if scores else 0
        print(f"{approach:<12} {mean:>10.3f} {len(scores):>10}")
else:
    print("No results to summarize. Ensure approaches are deployed to serving endpoints.")
