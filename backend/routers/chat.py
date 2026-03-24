import time
import logging
from fastapi import APIRouter, HTTPException
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

from backend.models.schemas import ChatRequest, ChatResponse
from backend.services.approach_registry import get_endpoint_name
from backend.services.databricks_client import get_workspace_client

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Route a question to the selected approach's serving endpoint."""
    endpoint_name = get_endpoint_name(request.approach)
    if not endpoint_name:
        raise HTTPException(status_code=404, detail=f"Unknown approach: {request.approach}")

    w = get_workspace_client()
    start = time.time()

    response = w.serving_endpoints.query(
        name=endpoint_name,
        messages=[ChatMessage(role=ChatMessageRole.USER, content=request.question)],
    )

    latency_ms = (time.time() - start) * 1000
    answer = response.choices[0].message.content if response.choices else ""
    trace_id = getattr(response, "databricks_output", {}).get("trace", {}).get("trace_id")

    return ChatResponse(
        answer=answer,
        trace_id=trace_id,
        approach=request.approach,
        latency_ms=round(latency_ms, 1),
    )
