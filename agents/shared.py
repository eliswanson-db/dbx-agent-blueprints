"""Shared utilities for agent modules -- SQL execution and Genie query."""
import os
import time

CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
SQL_WAREHOUSE_ID = os.getenv("SQL_WAREHOUSE_ID", "")
VS_METADATA_INDEX = f"{CATALOG}.{SCHEMA}.vs_table_metadata"


def query_table_metadata(question: str, k: int = 3) -> str:
    """Retrieve relevant table/column metadata docs via vector search."""
    from databricks.vector_search.client import VectorSearchClient

    vsc = VectorSearchClient(disable_notice=True)
    try:
        idx = vsc.get_index(index_name=VS_METADATA_INDEX)
        resp = idx.similarity_search(
            query_text=question, columns=["doc_type", "doc_text"], num_results=k
        )
        rows = resp.get("result", {}).get("data_array", [])
        return "\n\n".join(row[1] for row in rows if row[1])
    except Exception:
        return ""


def execute_sql(sql: str, max_rows: int = 50) -> tuple[list[dict], str]:
    """Execute SQL via Statement API with polling. Returns (rows, formatted_text)."""
    from databricks.sdk import WorkspaceClient

    wid = SQL_WAREHOUSE_ID or os.getenv("DATABRICKS_SQL_WAREHOUSE_ID", "")
    if not wid:
        return [], "(no SQL warehouse configured)"
    w = WorkspaceClient()
    resp = w.statement_execution.execute_statement(
        warehouse_id=wid, statement=sql, wait_timeout="0s",
    )
    stmt_id = resp.statement_id
    deadline = time.time() + 120
    while time.time() < deadline:
        status = w.statement_execution.get_statement(stmt_id)
        state = str(getattr(status.status, "state", "")).upper()
        if "SUCCEEDED" in state:
            cols = [c.name for c in (status.manifest.schema.columns or [])]
            rows = [dict(zip(cols, r)) for r in (status.result.data_array or [])[:max_rows]]
            if not rows:
                return rows, "(no rows returned)"
            header = " | ".join(cols)
            body = "\n".join(" | ".join(str(row.get(c, "")) for c in cols) for row in rows)
            return rows, f"{header}\n{body}"
        if "FAILED" in state or "CANCELED" in state:
            err = getattr(status.status, "error", None)
            return [], f"(SQL failed: {err})"
        time.sleep(2)
    return [], "(SQL timed out after 120s)"


def query_genie(question: str, timeout: int = 120) -> dict:
    """Query Genie space and return {answer, sql}."""
    from databricks.sdk import WorkspaceClient

    space_id = os.getenv("GENIE_SPACE_ID", "")
    if not space_id:
        return {"answer": "(no Genie space configured)", "sql": None}

    w = WorkspaceClient()
    conv = w.genie.start_conversation(space_id=space_id, content=question)
    conversation_id = conv.conversation_id
    message_id = conv.message_id
    deadline = time.time() + timeout

    while time.time() < deadline:
        msg = w.genie.get_message(
            space_id=space_id, conversation_id=conversation_id, message_id=message_id,
        )
        status_str = str(msg.status).upper()
        if "COMPLETED" in status_str or "FAILED" in status_str:
            break
        time.sleep(2)

    status_str = str(msg.status).upper() if msg else "NO_RESPONSE"
    if not msg or "FAILED" in status_str:
        error_detail = getattr(msg, "error", None) or getattr(msg, "error_message", None) or "unknown"
        return {"answer": f"Genie failed ({status_str}): {error_detail}", "sql": None}

    answer_text, sql_text = "", None
    for att in (msg.attachments or []):
        if hasattr(att, "text") and att.text:
            answer_text += att.text.content or ""
        if hasattr(att, "query") and att.query:
            sql_text = att.query.query
            if not answer_text and sql_text:
                try:
                    result = w.genie.get_message_query_result(
                        space_id=space_id, conversation_id=conversation_id,
                        message_id=message_id, attachment_id=att.id,
                    )
                    cols = [c.name for c in (result.statement_response.manifest.schema.columns or [])]
                    rows = result.statement_response.result.data_array or []
                    if rows:
                        header = " | ".join(cols)
                        body = "\n".join(" | ".join(str(v) for v in r) for r in rows[:50])
                        answer_text = f"{header}\n{body}"
                except Exception as e:
                    answer_text = f"(SQL executed but result fetch failed: {e})"

    if not answer_text:
        answer_text = f"Genie SQL: {sql_text}" if sql_text else "Genie returned no content"
    return {"answer": answer_text, "sql": sql_text}
