# Databricks notebook source
# MAGIC %md
# MAGIC # MAS + KA Manual Setup & Benchmark
# MAGIC
# MAGIC Standalone walkthrough for the **full manual path** to a **Databricks Agent Bricks Supervisor** orchestrating a **Knowledge Assistant (KA)** alongside **Genie** and **UC function** tools. Use this when UI-first setup is preferred or when automating via SDK piecemeal. Ends with **benchmark vs. simpler architectures** and an **optimization loop** outline (scorers, eval dataset, iteration).
# MAGIC
# MAGIC **Teaching Point:** **Agent Bricks** compresses integration work, but **governance** (data access, tool contracts, evaluation) remains manual. Document every human step here so the team can reproduce staging vs. prod.
# MAGIC
# MAGIC **Eval Focus:** Supervisor task success, KA citation quality, Genie SQL accuracy, handoff latency; log all to MLflow.

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-sdk databricks-agents mlflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Section 1: Create Knowledge Assistant (KA)
# MAGIC
# MAGIC **Goal.** Grounded document Q&A over curated corpora (e.g. protocols, IBs) with citations. In the workspace UI: create a Knowledge Assistant, attach Unity Catalog volumes or tables backing documents, configure embedding/serving defaults per org policy.
# MAGIC
# MAGIC **SDK path (sketch).** Use `WorkspaceClient` + Agent Bricks / Knowledge APIs (see current Databricks docs for resource names) to create or update the KA resource; capture **resource ID** in a notebook widget for later sections.

# COMMAND ----------

# TODO: Document exact UI clicks or SDK calls; store ka_resource_id widget / variable.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Section 2: Configure Genie Space
# MAGIC
# MAGIC **Goal.** Governed NL→SQL over approved tables in `catalog.schema`. Create a Genie Space, attach semantic model / curated tables, validate sample questions with analysts.
# MAGIC
# MAGIC **Checklist.** Table grants, row filters, **no PII** in training examples, documented synonyms for trial identifiers.

# COMMAND ----------

# TODO: Record genie_space_id; run 3–5 canonical SQL questions; paste pass/fail.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Section 3: Register UC Functions as Agent Tools
# MAGIC
# MAGIC **Goal.** Expose deterministic lookups (trial by NCT ID, cohort flags) as **Unity Catalog functions** and register them as **tools** usable by subagents or the supervisor (per product capabilities).
# MAGIC
# MAGIC **Practice.** One function = one semantic action; document args with COMMENT; integration-test from SQL editor before agent binding.

# COMMAND ----------

# TODO: List function FQNs; note grants to execution role; link to tool registration in UI/SDK.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Section 4: Create MAS Supervisor
# MAGIC
# MAGIC **Goal.** Supervisor delegates to **KA**, **Genie**, and **tool** agents. Define handoff rules: when to prefer SQL vs. docs; escalation on empty SQL results; refusal on conflicting numbers.
# MAGIC
# MAGIC **Traceability.** Enable MLflow tracing on invocations; tag subagent spans with `subagent=ka|genie|tools`.

# COMMAND ----------

# TODO: Document supervisor configuration resource ID; example end-user prompt; capture trace URL.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Section 5: Benchmark MAS vs Simpler Architectures
# MAGIC
# MAGIC **Goal.** On the **same** eval dataset used in E-02, compare **MAS** to **A-04 router** and **single KA** baseline. Log mean Correctness, p95 latency, error rate, and average handoff count.

# COMMAND ----------

# TODO: Implement — call `%run ./evals/E02_run_full_benchmark` pattern or import runners; restrict to mas vs baselines.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Section 6: Optimization Loop
# MAGIC
# MAGIC **Goal.** Close the loop: failing traces → scorer breakdown (E-01) → prompt/tool/schema fixes → re-run benchmark → promote only if **dominant** on agreed Pareto slice (E-03).
# MAGIC
# MAGIC **Cadence.** Weekly on small set; monthly full refresh with versioned dataset.

# COMMAND ----------

# TODO: Define promotion checklist (human audit N, regression thresholds); optional mlflow.genai.optimize_prompts / DSPy note.
