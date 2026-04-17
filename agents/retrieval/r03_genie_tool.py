"""R-03: Genie Tool -- standalone module for serving endpoint deployment.

Routes the question to a Genie space for NL-to-SQL, returns answer + generated SQL.
"""
import os
import time
from databricks.sdk import WorkspaceClient

CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
GENIE_SPACE_ID = os.getenv("GENIE_SPACE_ID", "")
GENIE_TIMEOUT_S = int(os.getenv("GENIE_TIMEOUT_S", "120"))

# Statement execution accepts any of these (deploy notebook uses SQL_WAREHOUSE_ID).
_WAREHOUSE_ENV_KEYS = ("SQL_WAREHOUSE_ID", "DATABRICKS_SQL_WAREHOUSE_ID", "WAREHOUSE_ID")


def _sql_warehouse_id() -> str:
    for k in _WAREHOUSE_ENV_KEYS:
        v = os.getenv(k, "").strip()
        if v:
            return v
    return ""


def _query_genie(space_id: str, question: str, timeout_s: int = GENIE_TIMEOUT_S) -> dict:
    w = WorkspaceClient()
    conv = w.genie.start_conversation(space_id=space_id, content=question)
    conversation_id = conv.conversation_id
    message_id = conv.message_id

    deadline = time.time() + timeout_s
    msg = None
    while time.time() < deadline:
        msg = w.genie.get_message(space_id=space_id, conversation_id=conversation_id, message_id=message_id)
        status_str = str(msg.status).upper()
        if "COMPLETED" in status_str or "FAILED" in status_str:
            break
        time.sleep(2)

    status_str = str(msg.status).upper() if msg else "NO_RESPONSE"
    if not msg or "FAILED" in status_str:
        error_detail = getattr(msg, 'error', None) or getattr(msg, 'error_message', None) or "unknown"
        return {"answer": f"Genie failed ({status_str}): {error_detail}", "sql": None}

    answer_text = ""
    sql_text = None
    attachments = msg.attachments or []

    for attachment in attachments:
        if hasattr(attachment, "text") and attachment.text:
            answer_text += attachment.text.content or ""
        if hasattr(attachment, "query") and attachment.query:
            q = attachment.query
            sql_text = q.query
            if not answer_text and q.query:
                try:
                    result = w.genie.get_message_query_result(
                        space_id=space_id, conversation_id=conversation_id,
                        message_id=message_id, attachment_id=attachment.id,
                    )
                    cols = [c.name for c in (result.statement_response.manifest.schema.columns or [])]
                    rows = result.statement_response.result.data_array or []
                    if rows:
                        header = " | ".join(cols)
                        body = "\n".join(" | ".join(str(v) for v in r) for r in rows[:50])
                        answer_text = f"SQL: {sql_text}\n\n{header}\n{body}"
                except Exception as e:
                    answer_text = f"Genie generated SQL: {sql_text} (result fetch error: {e})"

    if not answer_text:
        diag_parts = [f"status={msg.status}", f"num_attachments={len(attachments)}"]
        for i, a in enumerate(attachments):
            diag_parts.append(f"att[{i}]: type={type(a).__name__}, attrs={[k for k in dir(a) if not k.startswith('_')]}")
        answer_text = f"Genie returned no text. Diagnostics: {'; '.join(diag_parts)}"
        if sql_text:
            answer_text = f"Genie SQL: {sql_text}\n\n(No result rows extracted. {answer_text})"

    return {"answer": answer_text, "sql": sql_text}


def _load_genie_space_id_from_spark() -> str:
    """On Databricks cluster/notebook, read without a SQL warehouse."""
    try:
        from pyspark.sql import SparkSession

        spark = SparkSession.getActiveSession()
        if spark is None:
            return ""
        row = spark.sql(
            f"SELECT space_id FROM `{CATALOG}`.`{SCHEMA}`.`genie_config` "
            "WHERE space_name = 'genie_trials_analytics' LIMIT 1"
        ).collect()
        if row and row[0][0]:
            return str(row[0][0])
    except Exception:
        pass
    return ""


def _load_genie_space_id_from_warehouse() -> str:
    wh_id = _sql_warehouse_id()
    if not wh_id:
        return ""
    try:
        w = WorkspaceClient()
        sql = (
            f"SELECT space_id FROM `{CATALOG}`.`{SCHEMA}`.`genie_config` "
            "WHERE space_name = 'genie_trials_analytics' LIMIT 1"
        )
        resp = w.statement_execution.execute_statement(
            warehouse_id=wh_id, statement=sql, wait_timeout="15s"
        )
        rows = resp.result.data_array or []
        if rows and rows[0][0]:
            return str(rows[0][0])
    except Exception:
        pass
    return ""


def _load_genie_space_id() -> str:
    """Read genie_space_id from env, Spark (if active), or SQL warehouse statement API."""
    if GENIE_SPACE_ID:
        return GENIE_SPACE_ID
    sid = _load_genie_space_id_from_spark()
    if sid:
        return sid
    return _load_genie_space_id_from_warehouse()


def invoke(question: str) -> dict:
    """Run the Genie tool approach and return answer + SQL."""
    space_id = _load_genie_space_id()
    if not space_id:
        return {
            "answer": (
                "No genie_space_id configured. Set GENIE_SPACE_ID, or SQL_WAREHOUSE_ID (or "
                "DATABRICKS_SQL_WAREHOUSE_ID) so genie_config can be read via SQL, or run "
                "metagen_01–metagen_05 + persist_genie_config to populate genie_config."
            ),
            "sql_generated": None,
        }
    out = _query_genie(space_id, question)
    return {"answer": out.get("answer", ""), "sql_generated": out.get("sql")}
