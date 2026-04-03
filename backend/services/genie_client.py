import time
import logging
from typing import Optional
from backend.services.databricks_client import get_workspace_client

logger = logging.getLogger(__name__)


def ask_genie(space_id: str, question: str, timeout_seconds: int = 60) -> dict:
    """Send a question to a Genie space and poll for the response.

    Returns dict with 'status', 'answer', 'sql', 'result_table'.
    """
    w = get_workspace_client()

    conv = w.genie.start_conversation(space_id=space_id, content=question)
    conversation_id = conv.conversation_id
    message_id = conv.message_id

    deadline = time.time() + timeout_seconds
    msg = None
    while time.time() < deadline:
        msg = w.genie.get_message(
            space_id=space_id,
            conversation_id=conversation_id,
            message_id=message_id,
        )
        if msg.status in ("COMPLETED", "FAILED"):
            break
        time.sleep(2)

    if msg is None or msg.status != "COMPLETED":
        status = getattr(msg, "status", "TIMEOUT") if msg else "TIMEOUT"
        error = getattr(msg, "error", "unknown") if msg else "timeout"
        return {"status": status, "answer": f"Genie {status}: {error}", "sql": None, "result_table": None}

    return {"status": "COMPLETED", **_parse_genie_message(msg)}


def _parse_genie_message(msg) -> dict:
    """Extract answer text, SQL, and result table from Genie message attachments."""
    answer_text = ""
    sql_text = None
    result_rows = None
    for attachment in (msg.attachments or []):
        if hasattr(attachment, "text") and attachment.text:
            answer_text += attachment.text.content or ""
        if hasattr(attachment, "query") and attachment.query:
            sql_text = attachment.query.query
            if hasattr(attachment.query, "result") and attachment.query.result:
                result_rows = attachment.query.result
    return {"answer": answer_text, "sql": sql_text, "result_table": result_rows}


def extract_genie_answer(genie_result: dict) -> Optional[str]:
    """Extract the text answer from ask_genie() output."""
    if genie_result.get("status") != "COMPLETED":
        return None
    return genie_result.get("answer") or None
