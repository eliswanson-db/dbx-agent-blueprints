# Databricks notebook source
# MAGIC %md
# MAGIC # Persist Genie space IDs to genie_config

# COMMAND ----------

import os
from databricks.sdk import WorkspaceClient

dbutils.widgets.text("catalog_name", os.getenv("CATALOG_NAME", ""))
dbutils.widgets.text("schema_name", os.getenv("SCHEMA_NAME", "clinical_trials"))

catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
if not catalog or not schema:
    raise ValueError("catalog_name and schema_name are required")

prefix = f"{catalog}.{schema}"
# Single-space Genie title from metagen_pipeline/05_create_genie_space.py
canonical_analytics_title = f"{catalog}.{schema} Analytics"


def _space_id(s: dict) -> str:
    return (s.get("space_id") or s.get("id") or "").strip()


def _list_all_genie_spaces(w: WorkspaceClient):
    """List every Genie space (paginated GET /api/2.0/genie/spaces)."""
    all_spaces = []
    page_token = None
    page_size = 100
    for _ in range(500):
        query = {"page_size": str(page_size)}
        if page_token:
            query["page_token"] = page_token
        try:
            resp = w.api_client.do("GET", "/api/2.0/genie/spaces", query=query)
        except Exception:
            if not all_spaces and not page_token:
                resp = w.api_client.do("GET", "/api/2.0/genie/spaces")
                return resp.get("spaces", []) or []
            raise
        batch = resp.get("spaces", []) or []
        all_spaces.extend(batch)
        page_token = (resp.get("next_page_token") or "").strip() or None
        if not page_token:
            break
        if len(batch) < page_size:
            break
    return all_spaces


w = WorkspaceClient()
spaces_list = _list_all_genie_spaces(w)
matching = []
for s in spaces_list:
    title = (s.get("title") or "") or ""
    if title.startswith(prefix) and "Analytics" in title:
        matching.append(s)

primary = None
for s in matching:
    if ((s.get("title") or "").strip() == canonical_analytics_title):
        primary = s
        break
if primary is None and len(matching) == 1:
    primary = matching[0]
elif primary is None and len(matching) > 1:
    matching.sort(key=lambda x: x.get("title") or "")
    primary = matching[0]
    print(
        f"Warning: no space titled {canonical_analytics_title!r}; "
        "using first title after sort for genie_trials_analytics."
    )

rest = [s for s in matching if _space_id(s) != _space_id(primary)] if primary else []
rest.sort(key=lambda x: x.get("title") or "")

_gc = f"`{catalog}`.`{schema}`.`genie_config`"
spark.sql(
    f"""
CREATE TABLE IF NOT EXISTS {_gc} (
  space_name STRING,
  space_id STRING,
  updated_at TIMESTAMP
)
USING DELTA
"""
)
if not matching:
    print(f"No Genie spaces for prefix {prefix!r}")
else:

    def _merge(key: str, sid: str) -> None:
        esc_key = key.replace("'", "''")
        esc_sid = sid.replace("'", "''")
        spark.sql(
            f"""
        MERGE INTO {_gc} AS t
        USING (SELECT '{esc_key}' AS space_name, '{esc_sid}' AS space_id) AS s
        ON t.space_name = s.space_name
        WHEN MATCHED THEN UPDATE SET space_id = s.space_id, updated_at = current_timestamp()
        WHEN NOT MATCHED THEN INSERT (space_name, space_id, updated_at) VALUES (s.space_name, s.space_id, current_timestamp())
        """
        )
        print(f"Recorded {key} -> {sid}")

    if primary:
        _merge("genie_trials_analytics", _space_id(primary))
    for s in rest:
        title = s.get("title") or ""
        sid = _space_id(s)
        base = title.replace(" ", "_")[:80]
        key = f"{base}_{sid}"[:120]
        _merge(key, sid)
print("genie_config:")
display(spark.table(_gc))
