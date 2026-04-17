# Databricks notebook source
# MAGIC %md
# MAGIC # E-02: Full Benchmark Runner
# MAGIC
# MAGIC Runs **every benchmarked approach** (retrieval baselines, routers, ReAct, LangGraph, DSPy, MAS, etc.) against the **shared evaluation dataset** with the **shared scorer suite** from E-01. Persists per-approach, per-example results into the **`benchmark_results`** Delta table for downstream dashboards and Pareto analysis (E-03).
# MAGIC
# MAGIC **Teaching Point:** **Batch eval discipline** beats ad-hoc notebook scores: fixed dataset, fixed scorers, logged run lineage. Without a table contract, "which agent won?" becomes unanswerable after two sprints.
# MAGIC
# MAGIC **Eval Focus:** Throughput, failure rate, mean/median scores per scorer, cost proxies, and run reproducibility (git SHA, package versions).
# MAGIC
# MAGIC **Operational metrics (Delta `benchmark_results`):** Each row includes **`latency_ms`** (ms per aggregate row) and **`token_count`** (tokens, from serving `usage` when present). Synthetic scorer rows `latency_ms_mean` and `token_count_mean` support Pareto plots in E-03. **`estimated_cost_usd`** is optional: set widget rates below; when non-zero, per-call cost is derived from input/output token split when available, else blended **`usd_per_1k_tokens` × total tokens** (approximate; compare runs using the same rates).
# MAGIC
# MAGIC **MLflow:** After **`%pip install mlflow`**, call **`mlflow.set_tracking_uri("databricks")`** before **`set_experiment`** so metrics go to the workspace. **`enable_system_metrics_logging()`** is enabled for the run; **`mlflow.tracing.enable()`** runs **after** the benchmark loop so **`genai.evaluate`** uses a real tracer (enabling tracing *before* batch eval can duplicate **`tr-*`** on Databricks and break the harness). Runs use **`/Shared/{catalog}/agentbench/E02_full_benchmark`**. The parent run logs **`parent_mean_score`**, **`parent_result_rows`**, and **`parent_error_rows`**. Nested runs add **`eval_*` metrics** and **`genai_evaluate_aggregates.json`**.

# COMMAND ----------

# MAGIC %pip install -U -qqqq mlflow databricks-sdk databricks-agents databricks-openai
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import os

# Must run before any `import mlflow` / `mlflow.genai` (the scorers cell imports
# `mlflow.genai.scorers`). Otherwise `genai.evaluate` trace validation wraps predict_fn
# and raises: RuntimeError: generator didn't stop after throw()
os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("approaches", "", "Comma-separated approach short_ids (blank = all)")
dbutils.widgets.dropdown("mode", "full", ["full", "quick_test"], "Benchmark mode")
dbutils.widgets.dropdown(
    "quick_test_preset",
    "default",
    ["default", "retrieval_triplet"],
    "When mode=quick_test and approaches blank: default=R02,A02,R03 smoke; retrieval_triplet=R02,R04,R09",
)
dbutils.widgets.text("max_questions", "0", "Max questions (0 = all)")
dbutils.widgets.text("usd_per_1k_input", "0", "USD per 1k input/prompt tokens (0 = use blended only)")
dbutils.widgets.text("usd_per_1k_output", "0", "USD per 1k output/completion tokens (0 = use blended only)")
dbutils.widgets.text("usd_per_1k_tokens", "0.003", "Blended USD per 1k total tokens if split rates unused")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
approaches_filter = [a.strip() for a in dbutils.widgets.get("approaches").split(",") if a.strip()]
benchmark_mode = dbutils.widgets.get("mode")
quick_test_preset = dbutils.widgets.get("quick_test_preset")
max_questions = int(dbutils.widgets.get("max_questions") or "0")
usd_per_1k_input = float(dbutils.widgets.get("usd_per_1k_input") or "0")
usd_per_1k_output = float(dbutils.widgets.get("usd_per_1k_output") or "0")
usd_per_1k_tokens = float(dbutils.widgets.get("usd_per_1k_tokens") or "0")

QUICK_TEST_PRESETS = {
    "default": ["R02", "A02", "R03"],
    "retrieval_triplet": ["R02", "R04", "R09"],
}
QUICK_TEST_MAX_QUESTIONS = 5

if benchmark_mode == "quick_test":
    if not approaches_filter:
        approaches_filter = QUICK_TEST_PRESETS.get(quick_test_preset, QUICK_TEST_PRESETS["default"])
    if max_questions <= 0:
        max_questions = QUICK_TEST_MAX_QUESTIONS
    print(
        f"QUICK TEST MODE: preset={quick_test_preset}, approaches={approaches_filter}, max_questions={max_questions}"
    )

BENCHMARK_TABLE = f"{catalog}.evals.benchmark_results"

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

# Scorers: single source of truth with FastAPI + E-01 teaching notebook
import sys, os
_e02_root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd(), "..", ".."))
if _e02_root not in sys.path:
    sys.path.insert(0, _e02_root)
from backend.scorers.registry import (
    ensure_mlflow_genai_harness_patches,
    get_scorers,
    judge_model_uri,
    refresh_mlflow_request_ids,
    scorer_names_for_approach,
)
from backend.services.serving_trace import append_serving_trace_salt_to_user_message

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1: Conceptual Framing
# MAGIC
# MAGIC **Pipeline.** Load eval dataset (Delta or MLflow dataset URI) -> for each `approach_fn`, run `mlflow.genai.evaluate` inside a named run -> flatten outputs (scores, latency, tokens, optional estimated USD) -> append to `benchmark_results` with columns including `run_id`, `approach`, `tier`, `scorer`, `score`, `latency_ms`, `token_count`, `estimated_cost_usd`.
# MAGIC
# MAGIC **Idempotency.** Use `approach_name + dataset_version + git_sha` as a logical key so you can skip or overwrite prior batches intentionally.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC `run_approach_benchmark` wraps a single approach's predict_fn with `mlflow.genai.evaluate()`, logs config, and returns structured results. The `_build_predict_fn` helper constructs a predict function that queries a model serving endpoint.

# COMMAND ----------

import json
import time
import uuid
import hashlib
import traceback
import mlflow
from collections import defaultdict
from databricks.sdk import WorkspaceClient
from databricks_openai import DatabricksOpenAI

w = WorkspaceClient()
_oai = DatabricksOpenAI()

_call_metrics: list[dict] = []


def _run_id_from_handle(run_handle) -> str:
    """Read run UUID from the object returned by ``mlflow.start_run()`` (an ``ActiveRun``).

    On some DBR builds the handle can be a bare run_id ``str``; accept that.
    """
    if isinstance(run_handle, str):
        return run_handle
    info = getattr(run_handle, "info", None)
    if info is None:
        raise RuntimeError(
            "mlflow.start_run() returned a handle without .info — check MLflow version and "
            "tracking backend."
        )
    return info.run_id


def _estimate_cost_usd(usage, total_tokens: int, r_in: float, r_out: float, r_blend: float) -> float:
    """Approximate USD from usage; prefers prompt+completion split when rates and fields exist."""
    pt = ct = None
    if usage:
        pt = getattr(usage, "prompt_tokens", None)
        if pt is None:
            pt = getattr(usage, "input_tokens", None)
        ct = getattr(usage, "completion_tokens", None)
        if ct is None:
            ct = getattr(usage, "output_tokens", None)
    if pt is not None and ct is not None and r_in > 0 and r_out > 0:
        return (pt / 1000.0) * r_in + (ct / 1000.0) * r_out
    if r_blend > 0 and total_tokens:
        return (total_tokens / 1000.0) * r_blend
    return 0.0


def _build_predict_fn(endpoint_name: str, approach_id: str):
    """Build a predict_fn that queries a ChatAgent serving endpoint via the
    OpenAI-compatible chat completions API and returns BenchmarkPrediction."""
    def _approach(question: str) -> BenchmarkPrediction:
        t0 = time.perf_counter()
        wire = append_serving_trace_salt_to_user_message(question)
        resp = _oai.chat.completions.create(
            model=endpoint_name,
            messages=[{"role": "user", "content": wire}],
        )
        latency = (time.perf_counter() - t0) * 1000
        # ChatAgent endpoints return `messages` (not `choices`).
        # Parse from raw JSON to handle the non-standard response shape.
        resp_raw = json.loads(resp.model_dump_json())
        answer = ""
        if resp_raw.get("choices"):
            answer = resp_raw["choices"][0]["message"]["content"] or ""
        elif resp_raw.get("messages"):
            answer = resp_raw["messages"][-1].get("content", "") or ""
        if not _call_metrics:
            print(f"[agentbench] answer ({len(answer)} chars): {answer[:200]}")
        usage = resp.usage
        token_count = usage.total_tokens if usage else 0
        est_cost = _estimate_cost_usd(usage, token_count, usd_per_1k_input, usd_per_1k_output, usd_per_1k_tokens)
        _call_metrics.append({
            "question": question,
            "latency_ms": latency,
            "token_count": token_count,
            "estimated_cost_usd": est_cost,
        })
        print(f"[agentbench] endpoint returned answer ({len(answer)} chars): {answer[:100]}...")
        return BenchmarkPrediction(
            answer=answer, latency_ms=latency, token_count=token_count,
        )
    return make_predict_fn(_approach, approach_id)


def _log_genai_eval_aggregates_for_ui(results) -> None:
    """Duplicate genai.evaluate aggregate scores into standard metrics + a JSON artifact.

    Workspace UIs often attach GenAI evaluation results to assessments/traces, leaving the
    classic Metrics tab empty; this makes per-approach nested runs inspectable at a glance.
    """
    metrics = getattr(results, "metrics", None)
    if not isinstance(metrics, dict):
        metrics = dict(metrics) if metrics is not None else {}
    payload: dict = {}
    for raw_name, val in metrics.items():
        safe = "eval_" + "".join(c if c.isalnum() or c in "._" else "_" for c in str(raw_name))[:200]
        try:
            if isinstance(val, bool):
                mlflow.log_param(safe, str(val))
                payload[str(raw_name)] = val
            elif isinstance(val, (int, float)):
                mlflow.log_metric(safe, float(val))
                payload[str(raw_name)] = float(val)
            elif hasattr(val, "item"):
                f = float(val.item())
                mlflow.log_metric(safe, f)
                payload[str(raw_name)] = f
            else:
                s = str(val)[:1000]
                mlflow.log_param(safe + "_value", s)
                payload[str(raw_name)] = s
        except Exception:
            payload[str(raw_name)] = "<unlogged>"
    mlflow.log_text(json.dumps(payload, indent=2), "genai_evaluate_aggregates.json")
    if not metrics:
        mlflow.log_param("eval_aggregate_metrics_empty", "true")


def run_approach_benchmark(approach_fn, approach_name, dataset, scorers=None, parent_run_id=None):
    """Run mlflow.genai.evaluate for a single approach and return results + run_id.

    One **nested** run per approach so ``approach_name`` and other params are not overwritten on
    the parent run (MLflow forbids re-logging the same param key on one run_id).

    Call **inside** the parent ``with mlflow.start_run()`` block; pass ``parent_run_id`` from
    ``_run_id_from_handle`` on the parent handle.
    """
    from mlflow.environment_variables import MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION

    MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION.set(True)

    _kwargs: dict = {"run_name": f"benchmark_{approach_name}", "nested": True}
    if parent_run_id:
        _kwargs["parent_run_id"] = parent_run_id
    _nested = mlflow.start_run(**_kwargs)
    run_id = _run_id_from_handle(_nested)
    with _nested:
        mlflow.set_tag("benchmark_approach", approach_name)
        mlflow.log_param("approach_name", approach_name)
        mlflow.log_param("catalog", catalog)
        mlflow.log_param("schema", schema)
        mlflow.log_param("num_examples", len(dataset))
        mlflow.log_param("judge_model", judge_model_uri())
        mlflow.log_param("scorer_manifest", ",".join(scorer_names_for_approach(approach_name)))

        ensure_mlflow_genai_harness_patches()
        refresh_mlflow_request_ids(dataset, run_id=run_id)
        results = mlflow.genai.evaluate(
            data=dataset, predict_fn=approach_fn, scorers=scorers or [],
        )
        _log_genai_eval_aggregates_for_ui(results)
        rid = getattr(results, "run_id", None) or run_id
        if not rid:
            raise RuntimeError(
                "mlflow.genai.evaluate returned no run_id; check MLflow / Databricks tracking."
            )
        return results, rid


def flatten_results(results, approach_name, run_id, eval_rows, call_metrics):
    """Convert mlflow.genai.evaluate results + operational metrics into flat rows.

    Emits per-scorer rows (tier="all") from results.metrics, plus synthetic
    latency_ms_mean, token_count_mean, and estimated_cost_usd_mean rows broken down by tier.
    """
    flat = []
    all_latencies = [m["latency_ms"] for m in call_metrics]
    all_tokens = [m["token_count"] for m in call_metrics]
    all_costs = [m.get("estimated_cost_usd", 0.0) for m in call_metrics]
    mean_lat = sum(all_latencies) / len(all_latencies) if all_latencies else 0.0
    mean_tok = sum(all_tokens) / len(all_tokens) if all_tokens else 0.0
    mean_cost = sum(all_costs) / len(all_costs) if all_costs else 0.0

    def _row(tier, scorer, score, lat, tok, cost):
        return {
            "approach": approach_name, "tier": tier, "scorer": scorer,
            "score": float(score) if score is not None else 0.0,
            "run_id": run_id, "latency_ms": lat, "token_count": int(tok),
            "estimated_cost_usd": float(cost),
        }

    for metric_name, value in (results.metrics or {}).items():
        flat.append(_row("all", metric_name, value, mean_lat, mean_tok, mean_cost))

    flat.append(_row("all", "latency_ms_mean", mean_lat, mean_lat, mean_tok, mean_cost))
    flat.append(_row("all", "token_count_mean", mean_tok, mean_lat, mean_tok, mean_cost))
    flat.append(_row("all", "estimated_cost_usd_mean", mean_cost, mean_lat, mean_tok, mean_cost))

    q_to_tier = {r.get("question", ""): r.get("tier", "all") for r in eval_rows}
    tier_metrics = defaultdict(lambda: {"latencies": [], "tokens": [], "costs": []})
    for m in call_metrics:
        tier = q_to_tier.get(m["question"], "all")
        tier_metrics[tier]["latencies"].append(m["latency_ms"])
        tier_metrics[tier]["tokens"].append(m["token_count"])
        tier_metrics[tier]["costs"].append(m.get("estimated_cost_usd", 0.0))

    for tier, vals in tier_metrics.items():
        t_lat = sum(vals["latencies"]) / len(vals["latencies"]) if vals["latencies"] else 0.0
        t_tok = sum(vals["tokens"]) / len(vals["tokens"]) if vals["tokens"] else 0.0
        t_cost = sum(vals["costs"]) / len(vals["costs"]) if vals["costs"] else 0.0
        flat.append(_row(tier, "latency_ms_mean", t_lat, t_lat, t_tok, t_cost))
        flat.append(_row(tier, "token_count_mean", t_tok, t_lat, t_tok, t_cost))
        flat.append(_row(tier, "estimated_cost_usd_mean", t_cost, t_lat, t_tok, t_cost))

    return flat


_schema_migrated = False

def _ensure_benchmark_schema():
    """Add latency_ms / token_count / estimated_cost_usd columns if the table predates them."""
    global _schema_migrated
    if _schema_migrated:
        return
    cols = {r.col_name for r in spark.sql(f"DESCRIBE TABLE {BENCHMARK_TABLE}").collect()}
    if "latency_ms" not in cols:
        spark.sql(f"ALTER TABLE {BENCHMARK_TABLE} ADD COLUMNS (latency_ms DOUBLE)")
    if "token_count" not in cols:
        spark.sql(f"ALTER TABLE {BENCHMARK_TABLE} ADD COLUMNS (token_count INT)")
    if "estimated_cost_usd" not in cols:
        spark.sql(f"ALTER TABLE {BENCHMARK_TABLE} ADD COLUMNS (estimated_cost_usd DOUBLE)")
    _schema_migrated = True

def write_results_to_delta(rows: list[dict]):
    """Append result rows to the benchmark_results Delta table."""
    if not rows:
        return
    _ensure_benchmark_schema()
    values = []
    for r in rows:
        a = r["approach"].replace("'", "''")
        t = r["tier"].replace("'", "''")
        s = r["scorer"].replace("'", "''")
        lat = r.get("latency_ms", 0.0)
        tok = r.get("token_count", 0)
        cost = r.get("estimated_cost_usd", 0.0)
        values.append(f"('{a}', '{t}', '{s}', {r['score']}, '{r['run_id']}', {lat}, {tok}, {cost})")
    sql = (
        f"INSERT INTO {BENCHMARK_TABLE} "
        "(approach, tier, scorer, score, run_id, latency_ms, token_count, estimated_cost_usd) "
        f"VALUES {', '.join(values)}"
    )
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

import sys, os
try:
    _nb_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
    _bundle_root = os.path.normpath(os.path.join(_nb_dir, "..", ".."))
    if _bundle_root not in sys.path:
        sys.path.insert(0, _bundle_root)
    from backend.models.approach import APPROACHES
except ImportError:
    from dataclasses import dataclass
    @dataclass
    class _Approach:
        name: str; short_id: str; category: str; endpoint_name: str
    APPROACHES = {
        f"{a[1]}_{a[2]}": _Approach(name=a[0], short_id=a[1], category=a[3], endpoint_name=a[4])
        for a in [
            ("R-01: Prompt Stuffing",     "R01", "prompt_stuffing",     "retrieval", "agentbench-r01-prompt-stuffing"),
            ("R-02: Simple RAG",          "R02", "simple_rag",          "retrieval", "agentbench-r02-simple-rag"),
            ("R-03: Genie Tool",          "R03", "genie_tool",          "retrieval", "agentbench-r03-genie-tool"),
            ("A-01: ReAct Agent",         "A01", "react_agent",         "agent",     "agentbench-a01-react-agent"),
            ("A-02: LangGraph Multi-Step", "A02", "langgraph_agent",    "agent",     "agentbench-a02-langgraph-agent"),
            ("A-04: Simple Router",       "A04", "simple_router",       "agent",     "agentbench-a04-simple-router"),
        ]
    }
    print("WARNING: Could not import backend.models.approach; using inline fallback (deployed approaches only).")


def load_eval_dataset(catalog: str, schema: str = "evals") -> list[dict]:
    """Load rows from ``{catalog}.evals.eval_dataset_v1`` (same contract as ``helpers/common.py``).

    Defined here so E02 does not ``%run`` ``helpers/common`` (that module imports LangChain/VS deps).
    The ``schema`` widget names the clinical schema for endpoints; eval questions still live under ``evals``.
    """
    _ = schema
    df = spark.table(f"`{catalog}`.`evals`.eval_dataset_v1")
    return [row.asDict() for row in df.collect()]


eval_rows = load_eval_dataset(catalog, schema)
eval_data = []
for r in eval_rows:
    if not r.get("question"):
        continue
    facts = r.get("expected_facts") or []
    gold = "; ".join(facts) if isinstance(facts, list) else str(facts)
    # Per-row UUID: MLflow EvalItem uses request_id for trace context; hashing inputs alone
    # collides when the same question appears twice, causing duplicate tr- IDs on Databricks.
    eval_data.append(
        {
            "request_id": str(uuid.uuid4()),
            "inputs": {"question": r["question"]},
            "expectations": {"expected_response": gold},
        }
    )

if max_questions > 0 and len(eval_data) > max_questions:
    eval_data = eval_data[:max_questions]
    eval_rows = eval_rows[:max_questions]
    print(f"Truncated eval dataset to {max_questions} questions (mode={benchmark_mode})")

dataset_hash = hashlib.md5(str(sorted([r["inputs"]["question"] for r in eval_data])).encode()).hexdigest()[:12]

target_approaches = []
for key, approach in APPROACHES.items():
    if approaches_filter and approach.short_id not in approaches_filter:
        continue
    target_approaches.append((key, approach))

print(f"Eval dataset: {len(eval_data)} questions (hash: {dataset_hash})")
print(f"Approaches to benchmark: {[a.short_id for _, a in target_approaches]}")

# COMMAND ----------

# Pip-installed MLflow defaults to local file storage; workspace experiments would show empty runs.
import os

mlflow.set_tracking_uri("databricks")
# Force true: setdefault does not override cluster env "false"; must match widget cell above.
os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"
# Trace forensics (optional): ``AGENTBENCH_TRACE_DEBUG=1`` logs to logger ``agentbench.mlflow.trace``;
# add ``AGENTBENCH_TRACE_PRINT=1`` to mirror lines in cell output. See ``backend/scorers/registry.py``.
# Do not call ``mlflow.tracing.enable()`` before ``genai.evaluate``: it traces every judge/scorer
# call and can duplicate tr-* on Databricks; the harness also needs a real tracer (not NoOp).
# Enable tracing after the benchmark cell if you want workspace traces for later work.
mlflow.system_metrics.enable_system_metrics_logging()

# MLflow does not create workspace folders; /Shared/{catalog}/agentbench must exist first.
w.workspace.mkdirs(f"/Shared/{catalog}/agentbench")

mlflow.set_experiment(f"/Shared/{catalog}/agentbench/E02_full_benchmark")

all_results = []

_parent = mlflow.start_run(run_name=f"E02_benchmark_{dataset_hash}")
parent_run_id = _run_id_from_handle(_parent)
with _parent:
    mlflow.log_param("dataset_hash", dataset_hash)
    mlflow.log_param("num_examples", len(eval_data))
    mlflow.log_param("num_approaches", len(target_approaches))
    mlflow.log_param("approach_ids", [a.short_id for _, a in target_approaches])
    mlflow.log_param("judge_model", judge_model_uri())

    try:
        import subprocess

        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        mlflow.log_param("git_sha", git_sha)
    except Exception:
        pass

    mlflow.log_param("mlflow_version", mlflow.__version__)
    mlflow.log_param("usd_per_1k_input", usd_per_1k_input)
    mlflow.log_param("usd_per_1k_output", usd_per_1k_output)
    mlflow.log_param("usd_per_1k_tokens", usd_per_1k_tokens)

    benchmark_failures: list[dict] = []

    for i, (key, approach) in enumerate(target_approaches):
        print(f"\n[{i+1}/{len(target_approaches)}] Benchmarking {approach.short_id} ({approach.endpoint_name})...")
        _call_metrics.clear()
        predict_fn = _build_predict_fn(approach.endpoint_name, approach.short_id)
        scorers = get_scorers(approach.short_id)

        try:
            results, run_id = run_approach_benchmark(
                predict_fn, approach.short_id, eval_data, scorers, parent_run_id=parent_run_id
            )
            flat = flatten_results(results, approach.short_id, run_id, eval_rows, list(_call_metrics))
            all_results.extend(flat)
            print(f"  {approach.short_id}: {len(flat)} metric rows logged")
        except Exception as e:
            print(f"  {approach.short_id}: FAILED — {e}")
            traceback.print_exc()
            benchmark_failures.append(
                {
                    "approach": approach.short_id,
                    "error": str(e),
                    "traceback": traceback.format_exc(),
                }
            )
            all_results.append({
                "approach": approach.short_id, "tier": "all",
                "scorer": "error", "score": 0.0, "run_id": parent_run_id,
                "latency_ms": 0.0, "token_count": 0, "estimated_cost_usd": 0.0,
            })

    if benchmark_failures:
        mlflow.log_text(json.dumps(benchmark_failures, indent=2), "benchmark_failures.json")

    if all_results:
        write_results_to_delta(all_results)
        print(f"\nWrote {len(all_results)} result rows to {BENCHMARK_TABLE}")

    mlflow.log_param("total_result_rows", len(all_results))
    mlflow.log_metric("parent_result_rows", float(len(all_results)))
    if all_results:
        err_rows = sum(1 for r in all_results if r.get("scorer") == "error")
        mlflow.log_metric("parent_error_rows", float(err_rows))
        non_err = [r for r in all_results if r.get("scorer") != "error"]
        if non_err:
            scores = [float(r["score"]) for r in non_err]
            mlflow.log_metric("parent_mean_score", sum(scores) / len(scores))

# Optional: enable workspace tracing after batch eval (see comment above).
mlflow.tracing.enable()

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
