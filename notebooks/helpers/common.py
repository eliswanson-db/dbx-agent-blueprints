# Databricks notebook source
# MAGIC %md
# MAGIC # Shared Helpers
# MAGIC
# MAGIC Common utilities used by all retrieval and agent notebooks.
# MAGIC Import via `%run ../helpers/common` from any notebook in `notebooks/retrieval/` or `notebooks/agents/`.

# COMMAND ----------

import json, time, textwrap, uuid
from databricks_langchain import ChatDatabricks
from databricks.vector_search.client import VectorSearchClient
from databricks.sdk import WorkspaceClient

# COMMAND ----------

LLM_ENDPOINT = "databricks-claude-sonnet-4-6"
VS_ENDPOINT = "agentbench_vs_endpoint"


def get_llm(endpoint: str = LLM_ENDPOINT, **kwargs) -> ChatDatabricks:
    """Return a ChatDatabricks LLM instance."""
    return ChatDatabricks(endpoint=endpoint, temperature=0, max_tokens=2048, **kwargs)


def get_vs_client():
    """Return a VectorSearchClient."""
    return VectorSearchClient(disable_notice=True)


def get_vs_index(index_name: str):
    """Return a VectorSearch index handle."""
    return get_vs_client().get_index(index_name=index_name)


def vs_search(index_name: str, query: str, columns: list[str], num_results: int = 5) -> list[dict]:
    """Run a similarity search and return result rows as dicts."""
    idx = get_vs_index(index_name)
    resp = idx.similarity_search(query_text=query, columns=columns, num_results=num_results)
    rows = resp.get("result", {}).get("data_array", [])
    return [dict(zip(columns, row)) for row in rows]

# COMMAND ----------

def query_genie(space_id: str, question: str, timeout_s: int = 120) -> dict:
    """Send a question to a Genie space and poll until complete.

    Returns dict with keys: answer, sql, result_table (if any).
    """
    w = WorkspaceClient()
    conv = w.genie.start_conversation(space_id=space_id, content=question)
    conversation_id = conv.conversation_id
    message_id = conv.message_id

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        msg = w.genie.get_message(space_id=space_id, conversation_id=conversation_id, message_id=message_id)
        if msg.status in ("COMPLETED", "FAILED"):
            break
        time.sleep(2)

    if msg.status == "FAILED":
        return {"answer": f"Genie failed: {getattr(msg, 'error', 'unknown')}", "sql": None, "result_table": None}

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

# COMMAND ----------

def execute_read_sql(sql: str, catalog: str, schema: str) -> list[dict]:
    """Execute read-only SQL via Spark and return rows as list of dicts.

    Rejects any statement containing write keywords.
    """
    _blocked = {"INSERT", "UPDATE", "DELETE", "DROP", "CREATE", "ALTER", "TRUNCATE", "MERGE"}
    upper = sql.upper().strip()
    for kw in _blocked:
        if kw in upper.split():
            raise ValueError(f"Blocked write keyword in SQL: {kw}")
    spark.sql(f"USE CATALOG `{catalog}`")
    spark.sql(f"USE SCHEMA `{schema}`")
    df = spark.sql(sql)
    return [row.asDict() for row in df.collect()]


def load_eval_dataset(catalog: str, schema: str = "evals") -> list[dict]:
    """Load the eval dataset from the evals schema in Unity Catalog."""
    df = spark.table(f"`{catalog}`.`evals`.eval_dataset_v1")
    return [row.asDict() for row in df.collect()]


def ensure_mlflow_request_ids(rows: list[dict]) -> list[dict]:
    """Assign a unique ``request_id`` to each row when missing (in-place).

    MLflow ``EvalItem.from_dataset_row`` hashes ``inputs`` when ``request_id`` is absent, so
    duplicate questions produce duplicate trace IDs. Returns the same list for chaining.
    """
    for row in rows:
        row.setdefault("request_id", str(uuid.uuid4()))
    return rows


def refresh_mlflow_request_ids(rows: list[dict], *, run_id: str | None = None) -> list[dict]:
    """Assign a fresh ``request_id`` to every row (in-place).

    Use when the same ``eval_data`` list is passed to multiple ``mlflow.genai.evaluate`` calls
    (multi-approach benchmarks); see ``backend.scorers.registry.refresh_mlflow_request_ids``.
    """
    prefix = f"{run_id}-" if run_id else ""
    for row in rows:
        row["request_id"] = f"{prefix}{uuid.uuid4()}"
    return rows


# COMMAND ----------

def format_rows_as_text(rows: list[dict], max_chars: int = 80_000) -> str:
    """Format rows as a markdown table, truncating to max_chars."""
    if not rows:
        return "(no rows)"
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    total = len(header) + len(sep) + 2
    for row in rows:
        line = "| " + " | ".join(str(row.get(c, "")) for c in cols) + " |"
        total += len(line) + 1
        if total > max_chars:
            lines.append("| ... (truncated) |")
            break
        lines.append(line)
    return "\n".join(lines)


def format_chunks(chunks: list[str], sep: str = "\n\n---\n\n") -> str:
    """Join retrieved text chunks with separator."""
    return sep.join(chunks)

# COMMAND ----------

SYSTEM_PROMPT_CLINICAL = textwrap.dedent("""\
    You are a clinical trial data analyst. Answer questions using ONLY the provided context.
    If the context is insufficient, say so. Cite specific data points when possible.
    Use precise clinical terminology and include relevant statistics.""")
