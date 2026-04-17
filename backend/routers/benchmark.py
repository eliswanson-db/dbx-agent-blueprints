import os
import uuid
import time
import logging
from typing import Optional
from fastapi import APIRouter, BackgroundTasks

from backend.models.schemas import BenchmarkRequest, BenchmarkJobStatus
from backend.services.mlflow_client import get_benchmark_results
from backend.services.approach_registry import get_approach, get_endpoint_name
from backend.services.databricks_client import get_workspace_client, execute_sql
from backend.services.serving_trace import (
    append_serving_trace_salt_to_user_message,
    strip_driver_trace_nonce_from_question,
)
logger = logging.getLogger(__name__)
router = APIRouter(prefix="/benchmark", tags=["benchmark"])

CATALOG = os.getenv("CATALOG", "agentbench")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")

_jobs: dict[str, dict] = {}
_call_metrics: list[dict] = []
_schema_migrated = False


def _build_predict_fn(endpoint_name: str):
    """Build a predict_fn for mlflow.genai.evaluate.

    Parameter name must be ``question`` to match eval rows ``{"inputs": {"question": ...}}``.
    """
    from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

    w = get_workspace_client()

    def predict_fn(question, **_kwargs):
        # mlflow.genai.evaluate unpacks the full inputs dict into kwargs (question + harness fields).
        if isinstance(question, dict):
            q = str(question.get("question", "") or "")
        else:
            q = str(question)
        q = strip_driver_trace_nonce_from_question(q)
        t0 = time.perf_counter()
        wire = append_serving_trace_salt_to_user_message(q)
        resp = w.serving_endpoints.query(
            name=endpoint_name,
            messages=[ChatMessage(role=ChatMessageRole.USER, content=wire)],
            client_request_id=str(uuid.uuid4()),
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        answer = resp.choices[0].message.content if resp.choices else ""
        trace_id = None
        do = getattr(resp, "databricks_output", None)
        if isinstance(do, dict):
            tr = do.get("trace") or {}
            trace_id = tr.get("trace_id") if isinstance(tr, dict) else None
        tokens = getattr(resp, "usage", None)
        token_count = (tokens.total_tokens if tokens else 0) if tokens else 0
        _call_metrics.append({"question": q, "latency_ms": latency_ms, "token_count": token_count})
        return {
            "answer": answer,
            "trace_id": trace_id,
            "latency_ms": round(latency_ms, 1),
        }

    return predict_fn


def _load_eval_dataset(tiers: list[str] | None = None) -> list[dict]:
    """Load eval dataset rows from Delta, optionally filtered by tiers."""
    sql = f"SELECT * FROM {CATALOG}.evals.eval_dataset_v1"
    if tiers:
        tier_list = ", ".join(f"'{t}'" for t in tiers)
        sql += f" WHERE tier IN ({tier_list})"
    return execute_sql(sql)


def _ensure_benchmark_schema():
    """Add latency_ms / token_count columns if the table predates them."""
    global _schema_migrated
    if _schema_migrated:
        return
    table = f"{CATALOG}.evals.benchmark_results"
    rows = execute_sql(f"DESCRIBE TABLE {table}")
    cols = {r.get("col_name", r.get("column_name", "")) for r in rows}
    if "latency_ms" not in cols:
        execute_sql(f"ALTER TABLE {table} ADD COLUMNS (latency_ms DOUBLE)")
    if "token_count" not in cols:
        execute_sql(f"ALTER TABLE {table} ADD COLUMNS (token_count INT)")
    _schema_migrated = True


def _write_results(results: list[dict], run_id: str):
    """Write benchmark results to Delta via INSERT."""
    if not results:
        return
    _ensure_benchmark_schema()
    values = []
    for r in results:
        approach = r.get("approach", "").replace("'", "''")
        tier = r.get("tier", "").replace("'", "''")
        scorer = r.get("scorer", "").replace("'", "''")
        score = float(r.get("score", 0))
        lat = r.get("latency_ms", 0.0)
        tok = r.get("token_count", 0)
        values.append(f"('{approach}', '{tier}', '{scorer}', {score}, '{run_id}', {lat}, {tok})")
    sql = (
        f"INSERT INTO {CATALOG}.evals.benchmark_results "
        f"(approach, tier, scorer, score, run_id, latency_ms, token_count) "
        f"VALUES {', '.join(values)}"
    )
    execute_sql(sql)


def _run_benchmark_job(job_id: str, approaches: list[str], dataset_version: str,
                       tiers: list[str] | None = None, max_questions: int | None = None):
    """Background task: run mlflow.genai.evaluate per approach (E-01 scorer parity) and write results."""
    import mlflow
    from backend.scorers.registry import (
        ensure_mlflow_genai_harness_patches,
        get_scorers,
        judge_model_uri,
        refresh_mlflow_request_ids,
        scorer_names_for_approach,
    )
    from mlflow.environment_variables import MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION

    os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"
    MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION.set(True)

    _jobs[job_id]["status"] = "running"
    _jobs[job_id]["progress"] = 0.0

    eval_rows = _load_eval_dataset(tiers)
    if not eval_rows:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["detail"] = "No eval dataset rows found."
        return

    if max_questions and max_questions > 0:
        eval_rows = eval_rows[:max_questions]

    eval_data = []
    for row in eval_rows:
        q = row.get("question")
        if not q:
            continue
        item = {
            "request_id": str(uuid.uuid4()),
            "inputs": {"question": q},
        }
        facts = row.get("expected_facts") or []
        gold = "; ".join(facts) if isinstance(facts, list) else str(facts)
        if gold:
            item["expectations"] = {"expected_response": gold}
        eval_data.append(item)

    get_workspace_client().workspace.mkdirs("/Shared/agentbench")

    all_results = []
    total = len(approaches)
    q_to_tier = {r.get("question", ""): r.get("tier", "all") for r in eval_rows}

    for i, approach_id in enumerate(approaches):
        endpoint = get_endpoint_name(approach_id)
        approach_obj = get_approach(approach_id)
        short_id = approach_obj.short_id if approach_obj else ""
        if not endpoint or not short_id:
            logger.warning("Skipping unknown approach: %s", approach_id)
            continue

        scorers = get_scorers(short_id)
        manifest = scorer_names_for_approach(short_id)

        logger.info("Benchmarking %s (%s) [%d/%d] scorers=%s", approach_id, endpoint, i + 1, total, manifest)
        _call_metrics.clear()
        predict_fn = _build_predict_fn(endpoint)

        try:
            mlflow.set_experiment(f"/Shared/agentbench/benchmark_{short_id}")
            with mlflow.start_run(run_name=f"benchmark_{approach_id}_{job_id[:8]}") as run:
                mlflow.log_param("approach_id", approach_id)
                mlflow.log_param("short_id", short_id)
                mlflow.log_param("dataset_version", dataset_version)
                mlflow.log_param("judge_model", judge_model_uri())
                mlflow.log_param("scorer_manifest", ",".join(manifest))
                ensure_mlflow_genai_harness_patches()
                rid = run.info.run_id if hasattr(run, "info") else str(run)
                refresh_mlflow_request_ids(eval_data, run_id=rid)
                results = mlflow.genai.evaluate(
                    data=eval_data,
                    predict_fn=predict_fn,
                    scorers=scorers,
                )
                metrics_snapshot = list(_call_metrics)
                all_lat = [m["latency_ms"] for m in metrics_snapshot]
                all_tok = [m["token_count"] for m in metrics_snapshot]
                mean_lat = sum(all_lat) / len(all_lat) if all_lat else 0.0
                mean_tok = sum(all_tok) / len(all_tok) if all_tok else 0.0

                for scorer_name, value in (results.metrics or {}).items():
                    all_results.append({
                        "approach": short_id, "tier": "all", "scorer": scorer_name,
                        "score": float(value) if value is not None else 0.0,
                        "latency_ms": mean_lat, "token_count": int(mean_tok),
                    })
                all_results.append({"approach": short_id, "tier": "all", "scorer": "latency_ms_mean",
                                    "score": mean_lat, "latency_ms": mean_lat, "token_count": int(mean_tok)})
                all_results.append({"approach": short_id, "tier": "all", "scorer": "token_count_mean",
                                    "score": mean_tok, "latency_ms": mean_lat, "token_count": int(mean_tok)})

                from collections import defaultdict
                tier_agg = defaultdict(lambda: {"lat": [], "tok": []})
                for m in metrics_snapshot:
                    t = q_to_tier.get(m["question"], "all")
                    tier_agg[t]["lat"].append(m["latency_ms"])
                    tier_agg[t]["tok"].append(m["token_count"])
                for tier, vals in tier_agg.items():
                    t_lat = sum(vals["lat"]) / len(vals["lat"]) if vals["lat"] else 0.0
                    t_tok = sum(vals["tok"]) / len(vals["tok"]) if vals["tok"] else 0.0
                    all_results.append({"approach": short_id, "tier": tier, "scorer": "latency_ms_mean",
                                        "score": t_lat, "latency_ms": t_lat, "token_count": int(t_tok)})
                    all_results.append({"approach": short_id, "tier": tier, "scorer": "token_count_mean",
                                        "score": t_tok, "latency_ms": t_lat, "token_count": int(t_tok)})
        except Exception as e:
            logger.error("Benchmark failed for %s: %s", approach_id, e)
            all_results.append({
                "approach": short_id or approach_id, "tier": "all", "scorer": "error",
                "score": 0.0, "latency_ms": 0.0, "token_count": 0,
            })

        _jobs[job_id]["progress"] = (i + 1) / total

    run_id = job_id
    try:
        _write_results(all_results, run_id)
    except Exception as e:
        logger.error("Failed to write results: %s", e)

    _jobs[job_id]["status"] = "completed"
    _jobs[job_id]["progress"] = 1.0
    logger.info("Benchmark job %s completed: %d results", job_id, len(all_results))


@router.post("/run", response_model=BenchmarkJobStatus)
async def run_benchmark(request: BenchmarkRequest, background_tasks: BackgroundTasks):
    """Kick off a benchmark run for selected approaches against the eval dataset."""
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "queued", "approaches": request.approaches}
    background_tasks.add_task(
        _run_benchmark_job, job_id, request.approaches, request.dataset_version,
        request.tiers, request.max_questions,
    )
    return BenchmarkJobStatus(job_id=job_id, status="queued")


@router.get("/status/{job_id}", response_model=BenchmarkJobStatus)
async def get_status(job_id: str):
    """Check status of a benchmark job."""
    job = _jobs.get(job_id)
    if not job:
        return BenchmarkJobStatus(job_id=job_id, status="not_found")
    return BenchmarkJobStatus(job_id=job_id, status=job["status"], progress=job.get("progress"))


@router.get("/results", response_model=list[dict])
async def get_results(run_id: Optional[str] = None):
    """Return benchmark results from Delta table, falling back to MLflow experiment metrics."""
    from backend.services.mlflow_client import get_experiment_metrics

    results = get_benchmark_results()
    if run_id:
        results = [r for r in results if r.get("run_id") == run_id]
    if not results and not run_id:
        results = get_experiment_metrics()
    return results
