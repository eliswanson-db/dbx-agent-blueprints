"""R-01: Prompt Stuffing -- standalone module for serving endpoint deployment.

Dumps matching trial rows into the LLM context window. No retrieval ranking.
Uses Databricks SQL Statement API (via SDK) for query execution.
"""
import os
import textwrap
from databricks_langchain import ChatDatabricks
from databricks.sdk import WorkspaceClient
from langchain_core.messages import HumanMessage, SystemMessage

CATALOG = os.getenv("CATALOG", "agentbench")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
SQL_WAREHOUSE_ID = os.getenv("SQL_WAREHOUSE_ID", "")

SYSTEM_PROMPT = textwrap.dedent("""\
    You are a clinical trial data analyst. Answer questions using ONLY the provided context.
    If the context is insufficient, say so. Cite specific data points when possible.
    Use precise clinical terminology and include relevant statistics.""")

SQL_COHORT = f"""
SELECT trial_id, title, phase, status, indication, sponsor, start_date, primary_completion_date
FROM `{CATALOG}`.`{SCHEMA}`.trials
WHERE phase IN ('Phase III', 'Phase II/III') AND indication IN ('NSCLC', 'Breast Cancer', 'CRC', 'Melanoma', 'AML')
LIMIT 200
"""


def _execute_sql(sql: str) -> list[dict]:
    """Execute SQL via the Databricks SDK statement API."""
    w = WorkspaceClient()
    if SQL_WAREHOUSE_ID:
        resp = w.statement_execution.execute_statement(
            warehouse_id=SQL_WAREHOUSE_ID, statement=sql, wait_timeout="30s",
        )
        cols = [c.name for c in (resp.manifest.schema.columns or [])]
        rows = []
        for chunk in (resp.result.data_array or []):
            rows.append(dict(zip(cols, chunk)))
        return rows
    raise RuntimeError("SQL_WAREHOUSE_ID env var required for R01")


def _format_rows(rows: list[dict], max_chars: int = 80_000) -> str:
    if not rows:
        return "(no rows)"
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    total = sum(len(l) for l in lines)
    for row in rows:
        line = "| " + " | ".join(str(row.get(c, "")) for c in cols) + " |"
        total += len(line) + 1
        if total > max_chars:
            lines.append("| ... (truncated) |")
            break
        lines.append(line)
    return "\n".join(lines)


def invoke(question: str) -> dict:
    """Run the prompt stuffing approach and return answer + metadata."""
    rows = _execute_sql(SQL_COHORT)
    ctx = _format_rows(rows)
    user = f"Context (trial rows):\n{ctx}\n\nQuestion:\n{question}"
    llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user)])
    answer = resp.content if isinstance(resp.content, str) else str(resp.content)
    meta = getattr(resp, "response_metadata", {}) or {}
    usage = meta.get("token_usage") or {}
    tokens = int(usage.get("total_tokens", 0))
    return {"answer": answer, "sql_generated": SQL_COHORT.strip(), "token_count": tokens}
