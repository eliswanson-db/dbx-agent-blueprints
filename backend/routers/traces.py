import logging
from typing import Optional
from fastapi import APIRouter, HTTPException

from backend.services.mlflow_client import get_trace_detail as _get_trace_detail, search_traces

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/traces", tags=["traces"])


@router.get("/{trace_id}")
async def get_trace_detail(trace_id: str):
    """Return structured trace with nested span tree for the frontend TraceViewer."""
    detail = _get_trace_detail(trace_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Trace not found: {trace_id}")
    return detail


@router.get("")
async def list_traces(
    approach: Optional[str] = None,
    tier: Optional[str] = None,
    status: Optional[str] = None,
    max_results: int = 100,
):
    """Search traces with optional filters, returning frontend TraceSummary objects."""
    filters = []
    if approach:
        filters.append(f"tags.approach = '{approach}'")
    if tier:
        filters.append(f"tags.tier = '{tier}'")
    if status:
        filters.append(f"status = '{status}'")

    filter_string = " AND ".join(filters) if filters else None
    return search_traces(filter_string=filter_string, max_results=max_results)
