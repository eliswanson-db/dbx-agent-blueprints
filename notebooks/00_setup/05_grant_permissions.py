# Databricks notebook source
# MAGIC %md
# MAGIC # Grant UC Permissions for AgentBench App
# MAGIC
# MAGIC This notebook grants the **app service principal** (or any specified principal)
# MAGIC the minimum permissions needed to operate the AgentBench web application:
# MAGIC
# MAGIC | Securable | Grants |
# MAGIC |-----------|--------|
# MAGIC | Catalog | `USE CATALOG` |
# MAGIC | `clinical_trials` schema | `USE SCHEMA`, `SELECT` on all tables |
# MAGIC | `evals` schema | `USE SCHEMA`, `SELECT` on all tables, `MODIFY` on `benchmark_results` |
# MAGIC | UC functions | `EXECUTE` on all functions in `clinical_trials` |
# MAGIC
# MAGIC Run **after** `00_data_generation` and `04_eval_dataset` so all objects exist.

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("principal", "", "Principal (SP name, user, or group)")

catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()
principal = dbutils.widgets.get("principal").strip()

if not principal:
    raise ValueError("principal widget must be set (e.g. app service principal name)")

def grant(sql: str):
    print(f"  {sql}")
    spark.sql(sql)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Catalog-level access

# COMMAND ----------

grant(f"GRANT USE CATALOG ON CATALOG `{catalog}` TO `{principal}`")

# COMMAND ----------

# MAGIC %md
# MAGIC ## clinical_trials schema

# COMMAND ----------

grant(f"GRANT USE SCHEMA ON SCHEMA `{catalog}`.`{schema}` TO `{principal}`")
grant(f"GRANT SELECT ON SCHEMA `{catalog}`.`{schema}` TO `{principal}`")
grant(f"GRANT EXECUTE ON SCHEMA `{catalog}`.`{schema}` TO `{principal}`")

# COMMAND ----------

# MAGIC %md
# MAGIC ## evals schema

# COMMAND ----------

grant(f"GRANT USE SCHEMA ON SCHEMA `{catalog}`.`evals` TO `{principal}`")
grant(f"GRANT SELECT ON SCHEMA `{catalog}`.`evals` TO `{principal}`")
grant(f"GRANT MODIFY ON TABLE `{catalog}`.`evals`.`benchmark_results` TO `{principal}`")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verification

# COMMAND ----------

print(f"Grants for `{principal}`:")
for securable in [f"`{catalog}`", f"`{catalog}`.`{schema}`", f"`{catalog}`.`evals`"]:
    rows = spark.sql(f"SHOW GRANTS ON SCHEMA {securable}").filter(f"principal = '{principal}'").collect()
    for r in rows:
        print(f"  {securable}: {r['privilege']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC - **Principle of least privilege.** We grant `SELECT` (read) broadly but `MODIFY` (write) only on `benchmark_results` -- the single table the app writes to. Using `ALL PRIVILEGES` would let the app silently drop or alter clinical data tables, which is an audit failure in regulated environments.
# MAGIC - **`MODIFY` is scoped to one table**, not the schema. If new tables are added to the `evals` schema, the app cannot write to them until explicitly granted. This prevents accidental cross-table writes from bugs in the benchmark runner.
# MAGIC - **Schema-level grants propagate to future objects.** `GRANT SELECT ON SCHEMA` means the app automatically gets read access to new tables added to `clinical_trials`. This is intentional for read-only consumption but means you should audit schema membership periodically.
