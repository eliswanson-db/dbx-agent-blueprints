# Phase 4 — MAS + KA manual setup, full benchmark, customer guidance, notebook polish

Detailed wrap-up guide for **Agent Bricks Knowledge Assistant (KA)**, **Multi-Agent Supervisor (MAS)**, end-to-end benchmarking, and **publishable** notebook annotations. Say **“implement Phase 4”** (or use the Cursor prompt at the end) to execute this phase after Phases 0–3 are stable.

---

## Objective

Complete the **MAS + KA manual setup** notebook, run the **full benchmark suite**, generate the **customer guidance matrix**, and polish **all** notebooks with **expert-level** annotations (not prose that merely restates the code).

---

## Prerequisites

- **Phases 0–3 complete** (see `roadmaps/PHASE_0_DATA_FOUNDATION.md` … `PHASE_3_REACT_FASTAPI_APP.md`).
- **All 16 approaches** deployed to model serving endpoints (or at minimum a **core comparison set**: e.g. A-04, A-02, R-04, A-05, plus baselines R-03 / R-02 as needed for the matrix).
- **React app** deployed and functional (bundle + app resource), so stakeholders can explore approaches and traces alongside notebooks.

---

## Section 1: MAS + KA manual setup (`notebooks/setup_mas_ka_manual.py`)

The notebook stub already exists with **six** sections. Flesh out each with runnable cells, workspace-specific widgets (catalog, schema, endpoint names, `space_id`, service principal id), and cross-links to Phase 0 setup notebooks.

### 1. Create Knowledge Assistant

- Export **protocol documents** from **`protocol_amendments.rationale_text`** (and associated metadata) to files suitable for ingestion (e.g. one file per amendment or batched JSONL/markdown).
- Upload artifacts to a **Unity Catalog Volume** (dedicated path for KA corpus versioning).
- Create a **Vector Search** endpoint (or reuse `agentbench_vs_endpoint` if policy allows) and a **Delta Sync** index over the uploaded corpus (or over a Delta table backed by the same content).
- Register the **Knowledge Assistant** endpoint via **Agent Bricks** UI (knowledge source → index, model choice, instructions).
- **Test** the KA endpoint in **Playground** with **three** protocol-style questions (one L3-style rationale question, one amendment comparison, one eligibility nuance).

### 2. Configure Genie Space

- Reference **`metagen_pipeline/`** (dbxmetagen integration 01–05) and **`notebooks/00_setup/07_persist_genie_config.py`** for programmatic space build + `genie_config` persistence; use the Genie UI only for ad-hoc tweaks or a second space (e.g. operations).
- **Verify** Genie API access with the target **`space_id`** (start conversation, poll to completion, assert structured response).
- Add **all 20+ example SQL queries** documented for the space as **Instructions** (or equivalent space configuration) so Genie behavior is reproducible across workspaces.

### 3. Register UC functions as agent tools

- Reference **`notebooks/00_setup/03_uc_functions.py`** for function definitions and grants.
- **Test** each critical function via **`DatabricksFunctionClient`** (or workspace-standard SQL `SELECT <fn>(...)` smoke tests).
- **Grant** **`CAN_USE`** on the functions (and dependent tables) to the **service principal** used by the supervisor / serving identity.

### 4. Create MAS Supervisor

- In **Agent Bricks**, configure a **Supervisor Agent** with subagents: **KA** (protocol Q&A), **Genie** (NL-to-SQL), **UC functions** agent (tool-calling over governed SQL surfaces).
- Author supervisor **Instructions** for **question decomposition**, **routing**, and **conflict handling** (when to prefer tabular vs narrative evidence).
- **Test** with **five** benchmark-style questions **per tier** (L1–L4), drawn from or aligned with `eval_dataset_v1`.
- **Inspect MLflow traces** for routing decisions, subagent boundaries, and tool payloads (ensure traces are not collapsed into a single opaque span).

### 5. Benchmark MAS vs. simpler architectures

- Run the MAS endpoint through **`mlflow.genai.evaluate()`** with the **full scorer suite** from **`notebooks/evals/E01_scorer_definitions.py`** (`BENCHMARK_SCORERS`).
- Compare against at least:
  - **A-04** (simple router),
  - **A-02** (LangGraph),
  - **R-04** (Genie + RAG fusion).
- Produce a **comparison table** with:
  - **Correctness** (or primary aggregate scorer) **by tier** (L1–L4),
  - **Latency** (p50, p95),
  - **Token cost** per query (or per tier),
  - **When MAS wins** (emphasis: **L4** hybrid / multi-hop questions),
  - **Overhead cost** (extra latency + tokens vs. best single-route baseline).

### 6. Optimization loop

- Mine **routing failures** from traces (wrong subagent, redundant calls, missed Genie when SQL was required, etc.).
- Add **labeled routing examples** (or instruction patches) to improve supervisor behavior; version changes in MLflow or internal change log.
- Re-run a **benchmark subset** (e.g. all L4 + sampled L2/L3) to measure **delta** in correctness and cost.
- Generate the **final Customer Guidance Matrix** (below) from **measured** results, not placeholders.

---

## Customer Guidance Matrix

Use this as the **template**; replace qualitative cells (High/Medium/Low) with **numbers** from E02/E03 where available.

| Question Complexity | Recommended Architecture | Correctness | Latency | Cost | Notes |
|---|---|---|---|---|---|
| Simple lookup (L1) | R-03 Genie or A-04 Router | High | Low | Low | Overkill to use MAS for simple SQL |
| Multi-table analytics (L2) | R-06 UC Functions or R-07 SQL Writer | High | Medium | Medium | Genie also viable if well-instructed |
| Protocol reasoning (L3) | R-02 RAG or A-01 ReAct | Medium-High | Medium | Medium | Fine-chunk index (`vs_protocols_fine_chunk`) helps |
| Hybrid multi-hop (L4) | A-05 MAS or A-06 Planner-Executor | Highest | High | High | Only architectures that reliably handle L4 |
| Cost-sensitive production | A-04 Router | Medium | Low | Low | Best cost/quality ratio for mixed workloads |
| Maximum quality | A-07 LangGraph+DSPy Hybrid | Highest | Highest | Highest | DSPy optimization adds measurable lift |

---

## Polish checklist

For **every** notebook under `notebooks/` (setup, retrieval, agents, evals, MAS manual):

- [ ] Verify **`## What to notice`** cells contain **expert-level** content: invariants, failure signatures, tradeoffs, and “what would break in production”—not a restatement of the code.
- [ ] Confirm each **failure mode demo** uses a **concrete question** and shows **degraded behavior** (wrong number, wrong cite, tool loop, etc.), not a toy string.
- [ ] Ensure the **eval run** cell executes cleanly with **`mlflow.genai.evaluate()`** and the **shared** `BENCHMARK_SCORERS`.
- [ ] Add **token count** and **latency** tracking for **all** approaches (log as MLflow metrics/params or structured print + trace tags).
- [ ] Verify **MLflow traces** capture **tool calls** and **reasoning** boundaries (LangChain/DSPy autolog, Genie steps, vector search retrieval events).

---

## Cursor prompt

Implement Phase 4 of AgentBench: (1) Flesh out the `setup_mas_ka_manual.py` notebook with all 6 sections including working code for KA/Genie/MAS setup. (2) Run the full benchmark suite (**E02**) against all deployed approaches. (3) Generate the Customer Guidance Matrix from benchmark results. (4) Polish all notebook annotations — ensure every `## What to notice` cell has expert-level insight, every failure mode demo uses a concrete question, and every eval run uses the shared scorer suite.
