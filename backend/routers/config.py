"""Workspace-facing config for deep links (MLflow UI, etc.)."""

import os
from urllib.parse import quote

from fastapi import APIRouter

router = APIRouter(prefix="/config", tags=["config"])


@router.get("/mlflow")
def mlflow_ui_config():
    """Base URLs for MLflow experiment / traces in this workspace."""
    host = (os.getenv("DATABRICKS_HOST") or "").rstrip("/")
    exp_path = quote("/Shared/agentbench/E02_full_benchmark", safe="")
    return {
        "databricks_host": host,
        "experiments_base": f"{host}/mlflow/experiments" if host else "",
        "default_experiment_path": "/Shared/agentbench/E02_full_benchmark",
        "default_experiment_url": f"{host}/#mlflow/experiments?search={exp_path}" if host else "",
        "traces_base": f"{host}/mlflow/traces" if host else "",
    }
