# Databricks notebook source
# MAGIC %md
# MAGIC # Persist Genie space IDs to `genie_config`
# MAGIC
# MAGIC Reads Genie spaces whose titles match `{catalog}.{schema}*Analytics*` and MERGEs
# MAGIC into `{catalog}.{schema}.genie_config`. The first space is stored as **`genie_trials_analytics`**
# MAGIC for backward compatibility with R03.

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

w = WorkspaceClient()
resp = w.api_client.do("GET", "/api/2.0/genie/spaces")
spaces_list = resp.get("spaces", []) or []

matching = []
for s in spaces_list:
    title = (s.get("title") or "") or ""
    if title.startswith(prefix) and "Analytics" in title:
        matching.append(s)

matching.sort(key=lambda x: x.get("title") or "")

_gc = f"`{catalog}`.`{schema}`.`genie_config`"

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {_gc} (
  space_name STRING,
  space_id STRING,
  updated_at TIMESTAMP
)
USING DELTA
""")

if not matching:
    print(f"No Genie spaces found with title starting with {prefix!r} and containing 'Analytics'.")
else:
    for i, s in enumerate(matching):
        sid = s.get("space_id") or s.get("id")
        title = s.get("title") or ""
        esc_title = title.replace("'", "''")
        if i == 0:
            key = "genie_trials_analytics"
        else:
            key = title.replace(" ", "_")[:120]
        esc_key = key.replace("'", "''")
        spark.sql(f"""
        MERGE INTO {_gc} AS t
        USING (SELECT '{esc_key}' AS space_name, '{sid}' AS space_id) AS s
        ON t.space_name = s.space_name
        WHEN MATCHED THEN UPDATE SET space_id = s.space_id, updated_at = current_timestamp()
        WHEN NOT MATCHED THEN INSERT (space_name, space_id, updated_at) VALUES (s.space_name, s.space_id, current_timestamp())
        """)
        print(f"Recorded {key} -> {sid} ({esc_title})")

print("genie_config:")
display(spark.table(_gc))
