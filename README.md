# AgentBench: Agentic AI Teaching and Benchmarking Platform

## Overview

AgentBench is a **Databricks-native** project that serves three goals at once: it **teaches** practitioners the practical differences between agentic and retrieval-centric designs, it **benchmarks** many approaches on a **shared** synthetic clinical-trial lakehouse, and it produces **evidence** (MLflow evaluations and traces) suitable for **customer-facing** guidance on architecture choice. Notebooks and a small **React + FastAPI** application make results inspectable end to end—from raw tables to deployed endpoints and scored runs.

## Architecture

```mermaid
flowchart LR
  subgraph app [Databricks Apps]
    UI[React + FastAPI]
  end
  subgraph serving [Model Serving]
    EP[Model serving endpoints]
  end
  subgraph genie [Genie]
    G[2 Genie Spaces]
  end
  subgraph uc [Unity Catalog]
    T[6 clinical tables]
    VS[4 vector indexes]
    FN[8 UC functions]
  end
  subgraph mlflow [MLflow]
    TR[Traces]
    EV[Evaluations]
    EX[Experiments]
  end
  UI --> EP
  UI --> G
  EP --> G
  EP --> VS
  EP --> T
  EP --> FN
  G --> T
  EP --> mlflow
  G --> mlflow
```

At a glance: **Databricks Apps (React + FastAPI)** call **model serving endpoints** (which approaches are deployed is controlled by [`deploy_approaches`](resources/variables.yml)), **Genie** (primary analytics space from dbxmetagen + optional second space), **Unity Catalog** assets (**six** tables, **four** vector indexes, **eight** UC functions), and **MLflow** for **traces**, **evaluations**, and **experiments**.

## Install & deploy quickstart

### Prerequisites

- **Python** 3.11–3.12 (see [`.python-version`](.python-version))
- **[uv](https://docs.astral.sh/uv/)** for the local venv used by tests and optional local FastAPI work
- **Databricks CLI** authenticated to your workspace (`databricks auth login` or a configured profile)
- UC identity that can manage catalogs/schemas, jobs, volumes, and model serving in the target workspace

### Before first `agentbench_setup` (one-time in the workspace)

Do these **before** or **alongside** your first deploy so the setup job does not fail on missing infrastructure:

1. **Unity Catalog catalog** — Must **already exist** and be visible to the cluster identity. `00_data_generation` does not create catalogs (see notebook). Create the catalog in **Catalog Explorer** (or your platform process), then set `catalog` in the bundle to match.
2. **UC volume** — Create a managed volume for metagen/Genie exports, e.g. name matching [`volume_name`](resources/variables.yml) (default `agentbench_metadata`) under `${catalog}.${schema}`. If it is missing, metagen / Genie export steps can fail.
3. **`grant_principal`** (optional) — Set in [`resources/variables.yml`](resources/variables.yml) to your **Databricks App** service principal (or user) if you use the UI and need UC grants. Leave **empty** to **skip** grants; the setup job still **succeeds** (see [`05_grant_permissions.py`](notebooks/00_setup/05_grant_permissions.py)).
4. **Serving + models** — `sql_warehouse_id` must be a real warehouse ID. Foundation endpoints referenced for metagen / deploy must exist in the workspace.

**Vector Search:** [`01_vector_indexes.py`](notebooks/00_setup/01_vector_indexes.py) **creates** the endpoint named `vector_search_endpoint` if needed, **waits** until it is online, **creates** the four indexes with **retries and exponential backoff**, and **polls** until each index reports ready (with timeouts). Increase widget timeouts only if your workspace is slow to provision.

### 1. Install (local)

From the `parallel_workers/` repo root:

```bash
uv sync --all-groups
uv run pytest -q
```

Runtime deps and lockfile: [`pyproject.toml`](pyproject.toml), `uv.lock`. **Databricks notebooks** install **dbxmetagen** via `metagen_install_source` in [`resources/variables.yml`](resources/variables.yml) (not from this venv).

### 2. Configure the bundle

| Setting | Where | Notes |
|--------|--------|--------|
| `catalog`, `schema` | [`resources/variables.yml`](resources/variables.yml) and/or `targets.*.variables` in [`databricks.yml`](databricks.yml) | Namespace for tables and metagen outputs |
| `sql_warehouse_id` | `variables.yml` | Used by Genie, SQL tasks, and R-03 `genie_config` lookup on endpoints |
| `metagen_install_source` | `variables.yml` | Default **`auto`**: bundled `metagen_pipeline/vendor/dbxmetagen-*.whl` if present, else **`v0.8.5`** tag zip; override with `releases/0.8.x` branch zip URL, wheel path, or `git+https://...` |
| `vector_search_endpoint` | `variables.yml` | Name for the VS endpoint; notebook creates it if absent |
| `grant_principal` | `variables.yml` | App SP / user for UC grants; **empty** skips `grant_permissions` |
| `deploy_approaches` | `variables.yml` | Registered by `06_deploy_endpoints` |
| `benchmark_approaches` | `variables.yml` | **`agentbench_benchmark` only** — E-02 `short_id` list; defaults match `deploy_approaches`; use a smaller list (e.g. `R02,A02`) for a faster E2E without changing deploy |
| `quick_test_preset` | `variables.yml` | `default` (R02,A02,R03) or `retrieval_triplet` (R02,R04,R09) for **`agentbench_quick_test`** |
| UC **volume** | Create `${catalog}.${schema}.${volume_name}` if missing | Default `volume_name` is `agentbench_metadata`; required for metagen exports |

`notebook_task.base_parameters` substitute at **`bundle deploy`** time only — not from `bundle run --var` alone. Change catalog/schema/warehouse/install ref → **redeploy**.

### 3. Validate and deploy

```bash
databricks bundle validate -t dev
databricks bundle deploy -t dev
```

Use your profile (`-p`) and target (`-t`) as needed.

### 4. Run jobs (golden path)

1. **`agentbench_setup`** — Data, **vector search** (endpoint + indexes with wait/retry), **dbxmetagen** (`metagen_01` … `metagen_05`), **`persist_genie_config`**, UC functions, eval dataset, optional **grants** (`grant_principal` empty = skip).
2. **`agentbench_deploy_endpoints`** — Registers MLflow models and creates/updates serving endpoints; pass **`sql_warehouse_id`** consistent with `variables.yml` so R-03 can resolve `space_id` from **`genie_config`**.

```bash
databricks bundle run agentbench_setup -t dev
databricks bundle run agentbench_deploy_endpoints -t dev
```

**Setup vs scored evals:** `agentbench_setup` (including `04_eval_dataset`) **does not** run `mlflow.genai.evaluate` or populate scorer metrics. It builds `eval_dataset_v1`, ensures `benchmark_results` exists, and registers the dataset in MLflow under **`/Shared/{catalog}_agentbench_datasets`** (dataset lineage only). To produce scores, run **`agentbench_benchmark`** or **`agentbench_quick_test`**, or open **`notebooks/evals/E02_run_full_benchmark.py`**. Those runs log under **`/Shared/{catalog}/agentbench/E02_full_benchmark`** and append rows to **`{catalog}.evals.benchmark_results`**. For charts and Pareto analysis, run **`notebooks/evals/E03_analyze_results.py`** (reads Delta; primary view is the notebook, not the dataset-registration experiment).

**Quick checks after a benchmark:** In MLflow, open the **E02** experiment path above. **Nested** runs (one per approach) include **`eval_*` metrics** and **`genai_evaluate_aggregates.json`** so the Metrics / Artifacts tabs show scores; raw **`mlflow.genai.evaluate`** output may still surface mainly under **Evaluations** or trace views. The **parent** run lists **`parent_mean_score`**, **`parent_result_rows`**, **`parent_error_rows`**. In SQL: `SELECT approach, scorer, COUNT(*) AS n FROM catalog.evals.benchmark_results GROUP BY approach, scorer` (replace `catalog` with your UC catalog) to confirm rows landed.

**Empty runs in the Experiments UI:** Notebooks use **`%pip install mlflow`**, which replaces the cluster’s MLflow. The pip package defaults to **local file tracking** (`./mlruns`), so runs can appear under `/Shared/...` while **metrics, traces, and system metrics never reach the workspace**. E-02 / E-03 / `04_eval_dataset` call **`mlflow.set_tracking_uri("databricks")`** before **`set_experiment`**; E-02 also enables **tracing** and **system metrics** logging. Re-run after pulling; older runs may remain empty.

**`RESOURCE_DOES_NOT_EXIST` / missing parent folder:** MLflow does not create workspace directories. E-02 and E-03 **`mkdirs`** **`/Shared/{catalog}/agentbench`** via the Workspace API before **`set_experiment`** so a fresh catalog name does not fail.

**MLflow 3.x / `mlflow.genai.evaluate`:** Scorers must be **`mlflow.genai.scorers.base.Scorer`** instances (built-ins like **`Correctness()`**, or **`mlflow.genai.judges.make_judge`** for custom rubrics). Legacy **`make_genai_metric`** produces **`CallableEvaluationMetric`**, which **`genai.evaluate` rejects**—domain judges in **`backend/scorers/registry.py`** use **`make_judge`** with **`feedback_value_type=int`** instead.

3. **Benchmarks** (after endpoints **READY**):
   - **`agentbench_quick_test`** — E-02 in `quick_test` mode: **5 questions**, **`quick_test_preset`** (`default` = R02,A02,R03; `retrieval_triplet` = R02,R04,R09). Pass **`approaches`** via the notebook to override.
   - **`agentbench_benchmark`** — Full E-02; **`benchmark_approaches`** selects which `short_id`s to score (separate from **`deploy_approaches`**). Shrink the list for a cheap E2E check.
   - **Notebook** — Set **`approaches`**, **`max_questions`**, or **`mode`** for ad-hoc runs.

App limits, warehouse notes, and jobs-only workflows: [`docs/showcase/OPERATIONS.md`](docs/showcase/OPERATIONS.md).

### 5. Databricks App (optional)

Build the React app to `frontend/dist/`, then deploy the app defined in the bundle (`resources/apps.yml`, `app.yaml`). The UI is optional for benchmarks that hit serving endpoints directly.

---

## The 16 approaches

### Retrieval approaches (9)

| ID | Name | Description | Teaching point |
|----|------|-------------|----------------|
| R-01 | Prompt Stuffing | Dump all matching rows into the context window; no learned retrieval. | Token cost explosion and context window limits. |
| R-02 | Simple RAG | Embed question, similarity search, stuff top-k chunks. | Baseline semantic retrieval; weak on structured/numeric truth. |
| R-03 | Genie Tool | Route questions to Genie for NL-to-SQL. | Strong on aggregations; weak on unstructured protocol reasoning. |
| R-04 | Genie + RAG Fusion | Genie for structured facts plus vector search for narrative; merged answer. | Fusion quality depends on synthesis and conflict handling. |
| R-05 | Parallel vs Sequential | Compare fan-out vs chained Genie + RAG calls. | Latency vs quality; dependency-aware sequencing matters. |
| R-06 | UC Functions + RAG | Tool calls to governed UC functions, then RAG enrichment. | Typed tools vs free-form SQL; governance vs flexibility. |
| R-07 | Custom SQL Writer | LLM authors and runs arbitrary SQL. | Maximum flexibility and maximum operational risk. |
| R-08 | Plan-first vs Retrieve-first | Alternate ordering of planning and retrieval. | Ambiguous vs specific questions change which order wins. |
| R-09 | Enriched Genie | UC functions and RAG as context enrichers for Genie. | Advanced single-agent retrieval; instruction surface still matters. |

### Agent architectures (7)

| ID | Name | Description | Teaching point |
|----|------|-------------|----------------|
| A-01 | ReAct Agent | Reasoning loop with UC tool selection. | Early tool errors cascade through later steps. |
| A-02 | LangGraph Multi-Step | Explicit graph state and nodes (SQL vs RAG vs validate). | State is debuggable; graphs encode policy explicitly. |
| A-03 | DSPy Optimized | DSPy modules with few-shot / MIPRO-style optimization. | Prompts behave like trainable parameters; watch holdout L4. |
| A-04 | Simple Router | Classify question type; route to Genie, RAG, or both once. | Fast and explainable; brittle on hybrid edge cases. |
| A-05 | MAS Supervisor | Agent Bricks supervisor over KA, Genie, and UC subagents. | Strong on multi-hop; coordination latency and cost. |
| A-06 | Planner-Executor | Plan, execute, critic; optional replan. | Auditable plans; critics as quality gates. |
| A-07 | LangGraph + DSPy Hybrid | LangGraph orchestration with DSPy-optimized nodes. | Highest engineering effort; frameworks are complementary. |

Implementation details and failure-mode specs live in `roadmaps/PHASE_1_RETRIEVAL_NOTEBOOKS.md` and `roadmaps/PHASE_2_AGENT_NOTEBOOKS.md`. Endpoint naming follows `agentbench-<approach-slug>` (see `backend/models/approach.py`).

## Evaluation system

The **eval dataset** (`eval_dataset_v1`, created in `notebooks/00_setup/04_eval_dataset.py`) has **four tiers** (L1–L3: 50 each; L4 default **40** for smoke, **50** for a full **200**-question set — see the **`l4_question_count`** widget / `eval_l4_question_count` bundle variable), from straightforward SQL lookups to hybrid protocol-and-analytics tasks. **`notebooks/evals/E01_scorer_definitions.py`** defines the shared **`BENCHMARK_SCORERS`** suite (built-in MLflow GenAI scorers plus custom stubs such as SQL-focused scorers where applicable). **`notebooks/evals/E02_run_full_benchmark.py`** runs evaluations across deployed approaches and writes **`{catalog}.evals.benchmark_results`**; **`E03_analyze_results.py`** aggregates that table for charts and reporting. Tier design intentionally separates **lookup**, **multi-table analytics**, **protocol narrative**, and **multi-hop hybrid** stress tests so architecture differences show up in the metrics.

## Next steps (development)

- **[`roadmaps/PLAN_NEXT_AGENTBENCH.md`](roadmaps/PLAN_NEXT_AGENTBENCH.md)** — near-term checklist (ops, golden path, benchmarks, tests).
- **[`docs/showcase/OPERATIONS.md`](docs/showcase/OPERATIONS.md)** — warehouse, app limits, jobs-only deploy, judge env.

## Project structure (abbreviated)

```text
parallel_workers/
  databricks.yml
  databricks.jobs.yml        # Jobs-only bundle (no App) when workspace app limit hit
  app.yaml
  resources/                 # Bundle jobs, apps, variables (as configured)
  metagen_pipeline/          # Vendored dbxmetagen integration notebooks
  configurations/            # Metagen overrides (if used)
  roadmaps/
    PHASE_0_DATA_FOUNDATION.md
    PHASE_1_RETRIEVAL_NOTEBOOKS.md
    PHASE_2_AGENT_NOTEBOOKS.md
    PHASE_3_REACT_FASTAPI_APP.md
    PHASE_4_MAS_KA_POLISH.md
  notebooks/
    00_setup/                # Data, indexes, Genie, UC functions, eval dataset
    retrieval/               # R-01 .. R-09
    agents/                  # A-01 .. A-07
    evals/                   # E01 scorers, E02 benchmark, E03 analysis
    setup_mas_ka_manual.py   # MAS + KA manual (Agent Bricks) walkthrough
  agents/                    # Packaged agent code (LangGraph, DSPy, etc.)
  backend/                   # FastAPI services, models, approach registry
  frontend/                  # React UI (source; build to dist for app)
  tests/                     # Unit and integration tests
  legacy/                    # Earlier notebook patterns for reference
```

## Showcase (customer / internal)

Facilitator script, learning path, architecture matrix, operations (apps limit, warehouse IDs), and extension checklist live under **`docs/showcase/`**.

## Getting started (detail)

Follow **[Install & deploy quickstart](#install--deploy-quickstart)** first. Then:

1. **Implement or extend approaches** — `roadmaps/PHASE_1_RETRIEVAL_NOTEBOOKS.md`, `PHASE_2_AGENT_NOTEBOOKS.md`; redeploy endpoints after code changes.
2. **Run benchmarks** — `notebooks/evals/E02_run_full_benchmark.py` (or the `agentbench_benchmark` job); tune scorers in `E01`. MAS/KA polish: `roadmaps/PHASE_4_MAS_KA_POLISH.md`.

Upstream dbxmetagen pipeline reference: [`dbxmetagen/examples/integration/README.md`](https://github.com/databricks-industry-solutions/dbxmetagen/blob/main/examples/integration/README.md).

### dbxmetagen Genie pipeline (R-03)

**dbx-unifiedchat is not a dependency.** That repo is only an **example** of a multi-job Databricks app that can orchestrate ETL plus metadata-style stages in a similar *shape* to this bundle. AgentBench’s supported path is **dbxmetagen** plus the integration notebooks vendored under **`metagen_pipeline/`** and job tasks **`metagen_01`** … **`metagen_05`** and **`persist_genie_config`**.

Canonical upstream contract and pinning guidance: [dbxmetagen `examples/integration/README.md`](https://github.com/databricks-industry-solutions/dbxmetagen/blob/main/examples/integration/README.md).

#### Tier 1 (required for a green run)

1. **Catalog exists** in UC before `00_data_generation`; **volume** exists for metagen exports.
2. **`metagen_install_source`** in [`resources/variables.yml`](resources/variables.yml) points at a pip spec you trust (default **`auto`** → **`v0.8.5`** tag zip, or vendor wheel; `git+` installs fall back to that tag zip if git is missing). Use **`releases/0.8.x`** zip URL in variables if you want the moving patch line.
3. **`sql_warehouse_id`** is valid for Genie and statement execution; **`grant_principal`** set if you need UC grants for the app (optional — empty skips grants).
4. **`databricks bundle deploy`** after changing catalog, schema, warehouse, or install ref so `base_parameters` refresh.
5. After **`persist_genie_config`**, confirm **`genie_config`** has **`genie_trials_analytics`**; R-03 uses **`SQL_WAREHOUSE_ID`** on endpoints (or **`GENIE_SPACE_ID`**).

#### Tier 2 (upgrades and ops)

- On dbxmetagen upgrade: diff [`examples/integration/`](https://github.com/databricks-industry-solutions/dbxmetagen/tree/main/examples/integration) against `metagen_pipeline/`, port notebook changes, then bump `metagen_install_source`.
- Prefer the upstream README over duplicating long governance here.

## Phased implementation

| Phase | Focus | Primary deliverables | Effort (indicative) |
|-------|--------|----------------------|---------------------|
| 0 | Data foundation | Six Delta tables, four vector indexes, two Genie spaces, eight UC functions, 200-row eval dataset | 1–3 days (includes sync and UI steps) |
| 1 | Retrieval notebooks | R-01–R-09 implemented, traced, eval hooks, failure demos | 3–7 days |
| 2 | Agent notebooks | A-01–A-07 logged and deployed; endpoint smoke tests; E02-ready | 5–10 days |
| 3 | Application | React + FastAPI app on Databricks Apps; approach registry wired | 3–6 days |

**Phase 4** (MAS + KA manual setup, full benchmark pass, customer guidance matrix, notebook polish) is documented in **`roadmaps/PHASE_4_MAS_KA_POLISH.md`** and is typically scheduled after Phase 3 is stable.

## Key design decisions

- **Clinical trial schema:** Synthetic but relational data with protocols, amendments, AEs, and sites is **hard enough** that naive RAG or pure SQL shortcuts fail in identifiable ways—so benchmark deltas are **meaningful**.
- **MLflow as backbone:** All serious runs use **traces** and **`mlflow.genai.evaluate`** so comparisons are reproducible and customer conversations can cite **experiments**, not ad hoc screenshots.
- **DSPy and MLflow:** DSPy programs use **`mlflow.dspy.autolog()`** so optimization rounds remain comparable with LangChain-style runs.
- **Genie Conversation API:** Programmatic NL-to-SQL and space-specific instructions are first-class, matching how production apps trigger Genie rather than only using the UI.
- **Do not simplify the data:** Keeping rich text (`rationale_text`), many joins, and realistic volume preserves **L3/L4** difficulty; trimming the schema would collapse teaching value.
- **Expert annotations:** Notebooks use **`## What to notice`** sections to teach **invariants and failure modes**, not to duplicate code comments—aligned with customer-facing workshops and leave-behinds.

## License and support

Use and adapt AgentBench within your organization’s Databricks and compliance policies. For implementation detail, prefer the phase roadmaps and notebook headers over this README; they stay closer to the live bundle and widget defaults.
