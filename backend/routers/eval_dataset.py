import re
import logging
from typing import Optional
from fastapi import APIRouter, HTTPException

from backend.models.schemas import EvalQuestion
from backend.services.databricks_client import execute_sql, CATALOG
from backend.models.approach import APPROACHES

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/eval", tags=["eval"])

VALID_TIERS = {"L1", "L2", "L3", "L4"}
VALID_APPROACH_IDS = set(APPROACHES.keys())
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _validate_identifier(value: str, allowlist: set[str], label: str) -> str:
    if value not in allowlist:
        raise HTTPException(status_code=400, detail=f"Invalid {label}: {value!r}")
    return value


@router.get("/dataset", response_model=list[dict])
async def get_eval_dataset(tier: Optional[str] = None, limit: int = 200):
    """Browse the evaluation dataset with optional tier filter."""
    query = f"SELECT * FROM {CATALOG}.evals.eval_dataset_v1"
    conditions = []
    if tier:
        _validate_identifier(tier, VALID_TIERS, "tier")
        conditions.append(f"tier = '{tier}'")
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    limit = max(1, min(limit, 1000))
    query += f" ORDER BY question_id LIMIT {limit}"
    return execute_sql(query)


@router.get("/scores")
async def get_scores(approach: Optional[str] = None, tier: Optional[str] = None):
    """Return aggregated eval scores, optionally filtered."""
    query = f"SELECT * FROM {CATALOG}.evals.benchmark_results"
    conditions = []
    if approach:
        if not _SAFE_ID_RE.match(approach):
            raise HTTPException(status_code=400, detail=f"Invalid approach: {approach!r}")
        conditions.append(f"approach = '{approach}'")
    if tier:
        _validate_identifier(tier, VALID_TIERS, "tier")
        conditions.append(f"tier = '{tier}'")
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY approach, tier, scorer"
    return execute_sql(query)
