import time
import logging
from typing import Optional
from backend.services.databricks_client import get_workspace_client

logger = logging.getLogger(__name__)


def ask_genie(space_id: str, question: str, timeout_seconds: int = 60) -> dict:
    """Send a question to a Genie space and poll for the response.

    Returns dict with 'status' ('COMPLETED'|'FAILED'|'TIMEOUT') and 'result'.
    """
    w = get_workspace_client()

    conversation = w.genie.create_conversation(space_id=space_id)
    message = w.genie.create_message(
        space_id=space_id,
        conversation_id=conversation.conversation_id,
        content=question,
    )

    msg_id = message.message_id
    start = time.time()
    while time.time() - start < timeout_seconds:
        result = w.genie.get_message(
            space_id=space_id,
            conversation_id=conversation.conversation_id,
            message_id=msg_id,
        )
        if result.status in ("COMPLETED", "FAILED"):
            return {"status": result.status, "result": result}
        time.sleep(2)

    return {"status": "TIMEOUT"}


def extract_genie_answer(genie_result: dict) -> Optional[str]:
    """Extract the text answer from a Genie API response."""
    if genie_result.get("status") != "COMPLETED":
        return None
    # TODO: Parse the full Genie response structure (SQL, result table, narrative)
    result = genie_result.get("result")
    if result and hasattr(result, "attachments"):
        for att in result.attachments or []:
            if hasattr(att, "text") and att.text:
                return att.text.content
    return str(result)
