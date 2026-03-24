import os
import uuid
import time
import logging
from typing import Optional
from fastapi import APIRouter, BackgroundTasks

from backend.models.schemas import BenchmarkRequest, BenchmarkJobStatus, BenchmarkResult
from backend.services.mlflow_client import get_benchmark_results
from backend.services.approach_registry import get_approach, get_endpoint_name
from backend.services.databricks_client import get_workspace_client, execute_sql

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/benchmark", tags=["benchmark"])

CATALOG = os.getenv("CATALOG", "agentbench")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")

_jobs: dict[str, dict] = {}


def _build_predict_fn(endpoint_name: str):
    """Build a predict_fn that calls a serving endpoint for mlflow.genai.evaluate."""
    from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

    w = get_workspace_client()

    def predict_fn(question: str) -> dict:
        t0 = time.perf_counter()
        resp = w.serving_endpoints.query(
            name=endpoint_name,
            messages=[ChatMessage(role=ChatMessageRole.USER, content=question)],
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        answer = resp.choices[0].message.content if resp.choices else ""
        trace_id = getattr(resp, "databricks_output", {}).get("trace", {}).get("trace_id")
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


def _write_results(results: list[dict], run_id: str):
    """Write benchmark results to Delta via INSERT."""
    if not results:
        return
    values = []
    for r in results:
        approach = r.get("approach", "").replace("'", "''")
        tier = r.get("tier", "").replace("'", "''")
        scorer = r.get("scorer", "").replace("'", "''")
        score = float(r.get("score", 0))
        values.append(f"('{approach}', '{tier}', '{scorer}', {score}, '{run_id}')")
    sql = (
        f"INSERT INTO {CATALOG}.evals.benchmark_results (approach, tier, scorer, score, run_id) "
        f"VALUES {', '.join(values)}"
    )
    execute_sql(sql)


def _run_benchmark_job(job_id: str, approaches: list[str], dataset_version: str, tiers: list[str] | None = None):
    """Background task: run mlflow.genai.evaluate per approach and write results."""
    import mlflow
    from mlflow.genai.scorers import Correctness, RelevanceToQuery, Safety

    _jobs[job_id]["status"] = "running"
    _jobs[job_id]["progress"] = 0.0
    scorers = [Correctness(), RelevanceToQuery(), Safety()]

    eval_rows = _load_eval_dataset(tiers)
    if not eval_rows:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["detail"] = "No eval dataset rows found."
        return

    eval_data = []
    for row in eval_rows:
        q = row.get("question")
        if not q:
            continue
        item = {"inputs": {"question": q}}
        gold = row.get("gold_answer") or row.get("expected_response")
        if gold:
            item["expectations"] = {"expected_response": gold}
        eval_data.append(item)

    all_results = []
    total = len(approaches)

    for i, approach_id in enumerate(approaches):
        endpoint = get_endpoint_name(approach_id)
        if not endpoint:
            logger.warning("Skipping unknown approach: %s", approach_id)
            continue

        logger.info("Benchmarking %s (%s) [%d/%d]", approach_id, endpoint, i + 1, total)
        predict_fn = _build_predict_fn(endpoint)

        try:
            mlflow.set_experiment(f"/Shared/agentbench/benchmark_{approach_id}")
            with mlflow.start_run(run_name=f"benchmark_{approach_id}_{job_id[:8]}") as run:
                results = mlflow.genai.evaluate(
                    data=eval_data,
                    predict_fn=predict_fn,
                    scorers=scorers,
                )
                for scorer_name, value in (results.metrics or {}).items():
                    tier_tag = "all"
                    all_results.append({
                        "approach": approach_id,
                        "tier": tier_tag,
                        "scorer": scorer_name,
                        "score": float(value) if value is not None else 0.0,
                    })
        except Exception as e:
            logger.error("Benchmark failed for %s: %s", approach_id, e)
            all_results.append({
                "approach": approach_id,
                "tier": "all",
                "scorer": "error",
                "score": 0.0,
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
        _run_benchmark_job, job_id, request.approaches, request.dataset_version, request.tiers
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
