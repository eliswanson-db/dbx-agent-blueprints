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
    EP[7 agent architecture endpoints]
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

At a glance: **Databricks Apps (React + FastAPI)** call **model serving endpoints** (seven agent architectures plus retrieval patterns deployed similarly), **Genie spaces** (two) for programmatic and instructed NL-to-SQL, **Unity Catalog** assets (**six** tables, **four** vector indexes, **eight** UC functions), and **MLflow** for **traces**, **evaluations**, and **experiments**.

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

The **eval dataset** (`eval_dataset_v1`, created in `notebooks/00_setup/04_eval_dataset.py`) contains **200** questions in **four tiers** (L1–L4, **50** per tier), from straightforward SQL lookups to hybrid protocol-and-analytics tasks. **`notebooks/evals/E01_scorer_definitions.py`** defines the shared **`BENCHMARK_SCORERS`** suite (built-in MLflow GenAI scorers plus custom stubs such as SQL-focused scorers where applicable). **`notebooks/evals/E02_run_full_benchmark.py`** runs evaluations across deployed approaches; **`E03_analyze_results.py`** supports aggregation and reporting. Tier design intentionally separates **lookup**, **multi-table analytics**, **protocol narrative**, and **multi-hop hybrid** stress tests so architecture differences show up in the metrics.

## Project structure (abbreviated)

```text
parallel_workers/
  databricks.yml
  app.yaml
  resources/                 # Bundle jobs, apps, variables (as configured)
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

## Getting started

1. **Clone** this repository and open the `parallel_workers` root in your IDE.
2. **Deploy Phase 0 infrastructure:** run `databricks bundle deploy -t dev` (or your target), then execute the **setup job** defined in the bundle so catalogs, jobs, and permissions align with `resources/`.
3. **Run setup notebooks in order:** start with `notebooks/00_setup/00_data_generation.py`, then `01_vector_indexes.py`. Follow **`notebooks/00_setup/02_genie_spaces.py`** for **manual** Genie space creation in the UI plus API verification.
4. **Implement approaches:** use `roadmaps/PHASE_1_RETRIEVAL_NOTEBOOKS.md` and `roadmaps/PHASE_2_AGENT_NOTEBOOKS.md` to complete notebooks, deploy each pattern to a **model serving** endpoint, and validate with smoke queries.
5. **Deploy the app:** build the frontend (`frontend/`), deploy the **Databricks App** via the bundle, and confirm the FastAPI backend resolves endpoints and MLflow tracking from the workspace.
6. **Run benchmarks:** execute `notebooks/evals/E02_run_full_benchmark.py` against deployed endpoints; refine scorers in `E01` as needed. For MAS/KA and publishable guidance, follow `roadmaps/PHASE_4_MAS_KA_POLISH.md`.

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
