"""R-03: Genie Tool -- standalone module for serving endpoint deployment.

Routes the question to a Genie space for NL-to-SQL, returns answer + generated SQL.
"""
import os
import time
from databricks.sdk import WorkspaceClient

CATALOG = os.getenv("CATALOG", "agentbench")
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
        if msg.status in ("COMPLETED", "FAILED"):
            break
        time.sleep(2)

    if not msg or msg.status == "FAILED":
        return {"answer": f"Genie failed: {getattr(msg, 'error', 'unknown')}", "sql": None}

    answer_text = ""
    sql_text = None
    for attachment in (msg.attachments or []):
        if hasattr(attachment, "text") and attachment.text:
            answer_text += attachment.text.content or ""
        if hasattr(attachment, "query") and attachment.query:
            sql_text = attachment.query.query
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
