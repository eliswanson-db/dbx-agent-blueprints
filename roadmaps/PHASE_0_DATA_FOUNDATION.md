# Phase 0 — Data Foundation (AgentBench)

Detailed implementation guide. Say **“implement Phase 0”** to stand up all catalogs, tables, vector search, Genie spaces, UC tools, and the evaluation dataset.

---

## Objective

Create the **complete data infrastructure** for AgentBench:

| Asset | Count | Notes |
|-------|------:|-------|
| Delta tables (core clinical schema) | **6** | `trials`, `patients`, `adverse_events`, `lab_results`, `protocol_amendments`, `site_performance` |
| Vector Search indexes | **4** | Hosted on a single endpoint; see notebook `01_vector_indexes.py` |
| Genie spaces | **2** | `genie_trials_analytics`, `genie_operations` (UI + API verification) |
| Unity Catalog Python functions | **8** | Scalar UDFs returning JSON strings for agent/tool use |
| Evaluation dataset | **200** questions | 4 tiers × 50; table `eval_dataset_v1` under `{catalog}.evals` |

Supporting objects (e.g. `amendments_enriched`, fine-chunk tables) are created by the vector index notebook as documented there.

---

## Prerequisites

- **Databricks workspace** with **Unity Catalog** enabled.
- **Permissions** to create catalogs, schemas, tables, **Vector Search** endpoints and indexes, and **Genie** spaces (and to run SQL against your warehouse).
- **SQL warehouse** available for Genie and ad-hoc validation. Default warehouse ID referenced in setup: `9f4807aa9999e7f4` (override via widget in `02_genie_spaces.py` if needed).
- **Cluster / serverless** suitable for Spark + `dbldatagen` for `00_data_generation.py`.
- **Model serving endpoint** for LLM generation (default `databricks-meta-llama-3-3-70b-instruct`). Required by `00_data_generation.py` (rationale text) and `04_eval_dataset.py` (question diversification). Configure via `llm_endpoint` widget.

---

## Implementation status

All **five** setup notebooks are **implemented** in-repo:

| Notebook | Path | Status |
|----------|------|--------|
| Data generation | `notebooks/00_setup/00_data_generation.py` | **UPDATED** — dbldatagen six tables + LLM-generated `rationale_text` via `ai_query()` (800-1200 words per amendment) |
| Vector indexes | `notebooks/00_setup/01_vector_indexes.py` | **COMPLETE** — four indexes on `protocol_amendments`-derived corpora |
| Genie spaces | `notebooks/00_setup/02_genie_spaces.py` | **COMPLETE** — UI setup guide + API verification cells |
| UC functions | `notebooks/00_setup/03_uc_functions.py` | **COMPLETE** — eight Python scalar UDFs |
| Eval dataset | `notebooks/00_setup/04_eval_dataset.py` | **UPDATED** — 200 questions with LLM-diversified L1/L2 phrasings, natural L3/L4, `question_style` + `original_template` metadata |

Phase 0 work in practice is **execution + validation**, not greenfield authoring—unless your workspace catalog/schema names differ from defaults.

---

## Configuration defaults

Widgets are consistent across notebooks unless noted:

| Widget | Typical default | Purpose |
|--------|-----------------|--------|
| `catalog` | `agentbench` | Unity Catalog catalog |
| `schema` | `clinical_trials` | Clinical Delta schema |
| `vs_endpoint` | `agentbench_vs_endpoint` | Vector Search endpoint name (`01` only) |
| `sql_warehouse_id` | `9f4807aa9999e7f4` | Genie / SQL API (`02` only) |

Align widgets across all five runs so paths resolve consistently.

---

## Execution order

Run **in this order**. Do not skip dependency steps.

1. **`00_data_generation.py`** — Creates catalog (if needed), schema, and **all six core tables**. Nothing else in Phase 0 is meaningful without this.
2. **`01_vector_indexes.py`** — Depends on **`protocol_amendments`** (and related trial dimensions). Creates endpoint (if missing), enrichment/chunk prep tables, and **four** Delta Sync indexes.
3. **`02_genie_spaces.py`** — **Manual UI steps first** (space creation, table attachment, instructions). Then run API verification cells. Depends on **all six** clinical tables being queryable from the chosen warehouse.
4. **`03_uc_functions.py`** — Depends on **all six** tables (functions embed SQL against them). Re-runnable (`CREATE OR REPLACE FUNCTION`).
5. **`04_eval_dataset.py`** — Creates **`{catalog}.evals`** schema and **`eval_dataset_v1`**. Depends on catalog + knowledge of table names for embedded SQL in L1/L2 rows.

**Blocking rule:** wait for each long-running step to finish before the next (especially **Vector Search** initial sync and **Genie** space indexing after UI save).

---

## Per-notebook validation checklist

### `00_data_generation.py`

**Verify:**

- **Six tables** exist under `{catalog}.{schema}`: `trials`, `patients`, `adverse_events`, `lab_results`, `protocol_amendments`, `site_performance`.
- **Row counts** match notebook intent (e.g. ~5k trials; child tables scaled per generator spec—use the notebook’s printed summaries or `COUNT(*)` per table).
- **Referential integrity:**
  - Every `patients.trial_id` exists in `trials.trial_id`.
  - `adverse_events` / `lab_results` `patient_id` (and trial linkage where applicable) join cleanly to `patients`.
  - `protocol_amendments` / `site_performance` keys reference valid `trials`.
- **Rationale richness:** `protocol_amendments.rationale_text` should average **1,000+ characters** (LLM-generated prose with clinical detail, drug names, lab thresholds). Spot-check 10 rows — each should be 3-6 paragraphs, not template fill.

**Sample SQL patterns:**

```sql
-- Example: orphan check patients -> trials
SELECT COUNT(*) AS orphan_patients
FROM agentbench.clinical_trials.patients p
LEFT JOIN agentbench.clinical_trials.trials t ON p.trial_id = t.trial_id
WHERE t.trial_id IS NULL;
```

Adjust `agentbench` / `clinical_trials` if you overrode widgets.

---

### `01_vector_indexes.py`

**Verify:**

- Vector Search **endpoint** exists (default name `agentbench_vs_endpoint`).
- **Four indexes** are attached to that endpoint, per notebook naming (e.g. `vs_protocols_dense`, `vs_protocols_hybrid`, `vs_protocols_fine_chunk`, `vs_amendments_metadata` — confirm exact names in the notebook / UI).
- **Initial sync** completes (status **READY** or equivalent; no perpetual **PENDING** / **FAILED**).
- Supporting tables such as **`amendments_enriched`** (and fine-chunk source if used) exist and have rows.

**UI:** Catalog → Vector Search → open endpoint → confirm all four indexes listed and healthy.

---

### `02_genie_spaces.py`

**Verify:**

- **`genie_trials_analytics`** space exists with tables: `trials`, `patients`, `adverse_events`, `lab_results`.
- **`genie_operations`** space exists with tables: `site_performance`, `protocol_amendments` (metadata as documented).
- **Instructions** (example SQL) pasted per the notebook’s templates.
- **API verification:** run the notebook’s test calls; both spaces return sensible completions for **structured** test questions (counts, filters, aggregates).

**Failure to fix here** breaks R-03, R-04, R-05, R-09 later.

---

### `03_uc_functions.py`

**Verify** all **eight** functions exist in `{catalog}.{schema}` and return **parseable JSON** when invoked with valid arguments:

| Function | Purpose (high level) |
|----------|----------------------|
| `get_ae_summary` | AE counts / rates by trial and grade threshold |
| `get_patient_cohort` | Cohort filter by indication, phase, ECOG, prior therapy |
| `get_lab_trends` | Lab series for a patient / test / visit window |
| `get_site_performance` | Site-level operational metrics |
| `search_protocol_amendments` | Keyword-oriented amendment lookup |
| `get_survival_stats` | Survival aggregates by indication / phase / arm |
| `compare_arms` | Arm comparison for a trial + metric |
| `get_enrollment_funnel` | Enrollment funnel for a trial |

**Catalog query:**

```sql
SELECT routine_schema, routine_name, routine_type
FROM system.information_schema.routines
WHERE routine_catalog = 'agentbench'
  AND routine_schema = 'clinical_trials'
  AND routine_name IN (
    'get_ae_summary', 'get_patient_cohort', 'get_lab_trends', 'get_site_performance',
    'search_protocol_amendments', 'get_survival_stats', 'compare_arms', 'get_enrollment_funnel'
  );
```

Then `SELECT agentbench.clinical_trials.get_ae_summary('NCTxxxxxxxx', 3) AS j` and `json` validate client-side if desired.

---

### `04_eval_dataset.py`

**Verify:**

- Schema **`{catalog}.evals`** exists.
- Table **`eval_dataset_v1`** exists.
- **`COUNT(*) = 200`**.
- **50 rows per tier:** `tier` in `L1`, `L2`, `L3`, `L4` with counts 50 each.
- **`question_id` unique** across all rows (200 distinct values).

```sql
SELECT tier, COUNT(*) AS n
FROM agentbench.evals.eval_dataset_v1
GROUP BY tier
ORDER BY tier;

SELECT COUNT(*) AS total, COUNT(DISTINCT question_id) AS distinct_ids
FROM agentbench.evals.eval_dataset_v1;
```

- **`question_style`** column populated: values in (`direct`, `paraphrased`, `jargon`, `ambiguous`).
- **`original_template`** column populated for L1/L2 (pre-diversification text).
- **L3 questions** do NOT reference database table or column names — read 5 aloud to confirm they sound natural.
- **L4 questions** require both SQL and RAG to answer — neither alone suffices.
- `expected_facts` non-empty where intended; `ground_truth_sql` populated for L1/L2 per notebook design.

---

## Operational notes

- **Idempotency:** `00` overwrites or replaces tables per generator patterns; `01` overwrites derived tables; `03` uses `CREATE OR REPLACE FUNCTION`; `04` overwrites eval table per notebook logic. Safe for rebuild demos if you accept data churn.
- **Cost / time:** Vector Search endpoint creation and first sync are the usual long pole; Genie may need a few minutes after UI changes before API tests behave consistently.
- **MLflow:** `04` may log the dataset to MLflow for downstream benchmarks—check the notebook output for the registered dataset URI.

---

## Cursor prompt (paste as-is)

```
Run Phase 0 of AgentBench: execute all 5 setup notebooks in order on the Databricks workspace. Verify each step completes before moving to the next. Report the validation checklist results.
```

---

## Quick reference — artifact map

| Artifact | Location / name |
|----------|-----------------|
| Core tables | `{catalog}.{schema}.*` (six tables) |
| Eval table | `{catalog}.evals.eval_dataset_v1` |
| VS endpoint | widget `vs_endpoint` (default `agentbench_vs_endpoint`) |
| Genie spaces | `genie_trials_analytics`, `genie_operations` |
| UC UDFs | `{catalog}.{schema}.get_*`, `search_protocol_amendments`, `compare_arms`, … |

Next phase: **`PHASE_1_RETRIEVAL_NOTEBOOKS.md`**.
