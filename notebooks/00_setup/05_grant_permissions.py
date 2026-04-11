# Databricks notebook source
# MAGIC %md
# MAGIC # Grant UC Permissions for AgentBench App
# MAGIC
# MAGIC This notebook grants the **app service principal** (or any specified principal)
# MAGIC the minimum permissions needed to operate the AgentBench web application.
# MAGIC If **`principal`** is empty, the notebook **skips** grants (so `agentbench_setup` still succeeds)
# MAGIC — set [`grant_principal`](../../resources/variables.yml) and redeploy to apply grants.
# MAGIC
# MAGIC | Securable | Grants |
# MAGIC |-----------|--------|
# MAGIC | Catalog | `USE CATALOG` |
# MAGIC | clinical schema | `USE SCHEMA`, `SELECT`, `EXECUTE` |
# MAGIC | `evals` schema | `USE SCHEMA`, `SELECT`, `MODIFY` on `benchmark_results` |
# MAGIC
# MAGIC Run **after** `00_data_generation` and `04_eval_dataset` so all objects exist.

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")
dbutils.widgets.text("principal", "", "Principal (SP name, user, or group) — optional")

catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()
principal = dbutils.widgets.get("principal").strip()

if not principal:
    print(
        "SKIP: grant_permissions — no `principal` set. "
        "Set `grant_principal` in resources/variables.yml (bundle deploy) or the job parameter `principal` "
        "to your Databricks App service principal, then re-run this task."
    )
else:

    def grant(sql: str):
        print(f"  {sql}")
        spark.sql(sql)

    grant(f"GRANT USE CATALOG ON CATALOG `{catalog}` TO `{principal}`")
    grant(f"GRANT USE SCHEMA ON SCHEMA `{catalog}`.`{schema}` TO `{principal}`")
    grant(f"GRANT SELECT ON SCHEMA `{catalog}`.`{schema}` TO `{principal}`")
    grant(f"GRANT EXECUTE ON SCHEMA `{catalog}`.`{schema}` TO `{principal}`")
    grant(f"GRANT USE SCHEMA ON SCHEMA `{catalog}`.`evals` TO `{principal}`")
    grant(f"GRANT SELECT ON SCHEMA `{catalog}`.`evals` TO `{principal}`")
    grant(f"GRANT MODIFY ON TABLE `{catalog}`.`evals`.`benchmark_results` TO `{principal}`")

    print(f"Grants for `{principal}`:")
    for securable in [f"`{catalog}`", f"`{catalog}`.`{schema}`", f"`{catalog}`.`evals`"]:
        rows = spark.sql(f"SHOW GRANTS ON SCHEMA {securable}").filter(f"principal = '{principal}'").collect()
        for r in rows:
            print(f"  {securable}: {r['privilege']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC - **Least privilege:** `MODIFY` only on `benchmark_results`.
# MAGIC - **Schema-level SELECT** on `clinical_trials` applies to new tables — audit schema membership periodically.
