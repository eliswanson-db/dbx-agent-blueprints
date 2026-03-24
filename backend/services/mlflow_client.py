import os
import logging
from typing import Optional
import mlflow

logger = logging.getLogger(__name__)

MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "/Shared/agentbench/traces")


def get_trace_detail(trace_id: str) -> Optional[dict]:
    """Return a trace formatted for the frontend: {trace_id, spans} with nested children tree."""
    trace = mlflow.get_trace(trace_id)
    if trace is None:
        return None
    trace_dict = trace.to_dict()
    raw_spans = trace_dict.get("data", {}).get("spans", [])
    return {
        "trace_id": trace_id,
        "spans": _build_span_tree(raw_spans),
    }


def _build_span_tree(raw_spans: list[dict]) -> list[dict]:
    """Convert flat MLflow spans (with parent_id) into a nested tree (with children)."""
    nodes: dict[str, dict] = {}
    for s in raw_spans:
        span_id = s.get("context", {}).get("span_id", s.get("span_id", ""))
        nodes[span_id] = {
            "span_id": span_id,
            "name": s.get("name", ""),
            "parent_id": s.get("parent_id"),
            "attributes": s.get("attributes", {}),
            "children": [],
        }

    roots: list[dict] = []
    for node in nodes.values():
        pid = node.pop("parent_id", None)
        if pid and pid in nodes:
            nodes[pid]["children"].append(node)
        else:
            roots.append(node)
    return roots


def search_traces(
    experiment_name: str = MLFLOW_EXPERIMENT,
    filter_string: Optional[str] = None,
    max_results: int = 100,
) -> list[dict]:
    """Search MLflow traces, returning frontend-compatible TraceSummary dicts."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        return []
    traces_df = mlflow.search_traces(
        experiment_ids=[experiment.experiment_id],
        filter_string=filter_string,
        max_results=max_results,
    )
    if not hasattr(traces_df, "to_dict"):
        return []
    records = traces_df.to_dict(orient="records")
    return [_normalize_trace_summary(r) for r in records]


def _normalize_trace_summary(row: dict) -> dict:
    """Map MLflow DataFrame columns to the frontend TraceSummary shape."""
    return {
        "trace_id": row.get("request_id", row.get("trace_id", "")),
        "name": row.get("request_metadata", {}).get("name") if isinstance(row.get("request_metadata"), dict) else None,
        "status": row.get("status", row.get("state", "")),
        "start_time_ms": row.get("timestamp_ms"),
        "duration_ms": row.get("execution_time_ms"),
    }


def get_experiment_metrics(experiment_prefix: str = "/Shared/agentbench") -> list[dict]:
    """Aggregate benchmark scorer results across all agentbench experiments.

    Searches for experiments matching the prefix and collects run metrics.
    Returns list of {approach, scorer, score, run_id} dicts.
    """
    client = mlflow.MlflowClient()
    experiments = client.search_experiments(filter_string=f"name LIKE '{experiment_prefix}%'")

    results = []
    for exp in experiments:
        runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=10, order_by=["start_time DESC"])
        for run in runs:
            approach = run.data.params.get("approach_id", exp.name.split("/")[-1])
            for metric_name, metric_value in run.data.metrics.items():
                results.append({
                    "approach": approach,
                    "scorer": metric_name,
                    "score": metric_value,
                    "run_id": run.info.run_id,
                })
    return results


CATALOG = os.getenv("CATALOG", "agentbench")


def get_benchmark_results() -> list[dict]:
    """Read benchmark results from the Delta table via SQL."""
    from backend.services.databricks_client import execute_sql
    return execute_sql(f"SELECT * FROM {CATALOG}.evals.benchmark_results ORDER BY approach, tier")
