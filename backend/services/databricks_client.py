import os
import time
import logging
from functools import lru_cache
from databricks.sdk import WorkspaceClient

logger = logging.getLogger(__name__)

CATALOG = os.getenv("CATALOG", "agentbench")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
SQL_WAREHOUSE_ID = os.getenv("SQL_WAREHOUSE_ID")

MAX_RETRIES = 3
RETRY_BACKOFF_S = 2.0


@lru_cache(maxsize=1)
def get_workspace_client() -> WorkspaceClient:
    return WorkspaceClient()


def execute_sql(query: str, retries: int = MAX_RETRIES) -> list[dict]:
    """Execute a SQL query via the Statement Execution API with retry on transient failures."""
    from databricks.sdk.service.sql import StatementState

    w = get_workspace_client()
    last_err = None

    for attempt in range(retries):
        try:
            response = w.statement_execution.execute_statement(
                warehouse_id=SQL_WAREHOUSE_ID,
                statement=query,
                wait_timeout="30s",
            )

            while response.status.state in (StatementState.PENDING, StatementState.RUNNING):
                time.sleep(1)
                response = w.statement_execution.get_statement(response.statement_id)

            if response.status.state != StatementState.SUCCEEDED:
                raise RuntimeError(f"SQL failed: {response.status.error}")

            if not response.manifest or not response.result:
                return []

            columns = [col.name for col in response.manifest.schema.columns]
            rows = []
            for chunk in (response.result.data_array or []):
                rows.append(dict(zip(columns, chunk)))
            return rows

        except RuntimeError:
            raise
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                wait = RETRY_BACKOFF_S * (2 ** attempt)
                logger.warning("SQL attempt %d failed (%s), retrying in %.1fs", attempt + 1, e, wait)
                time.sleep(wait)
            else:
                logger.error("SQL failed after %d attempts: %s", retries, e)

    raise RuntimeError(f"SQL failed after {retries} retries: {last_err}")


def get_table_schema(table_name: str) -> list[dict]:
    """Return column metadata for a Unity Catalog table."""
    rows = execute_sql(f"DESCRIBE TABLE {fq(table_name)}")
    return [{"col_name": r.get("col_name", ""), "data_type": r.get("data_type", "")} for r in rows]


def fq(table: str) -> str:
    """Fully-qualified table name."""
    return f"{CATALOG}.{SCHEMA}.{table}"
