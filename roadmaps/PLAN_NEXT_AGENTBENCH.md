# Next plan: AgentBench (parallel_workers)

Active development belongs in **this repo** (`hackathons/parallel_workers`). **dbxmetagen** integration and Genie-library MLflow work are tracked separately in [`dbxmetagen/docs/ROADMAP_PARALLEL_WORKERS_HANDOFF.md`](../../industry_solutions_dbxmetagen/dbxmetagen/docs/ROADMAP_PARALLEL_WORKERS_HANDOFF.md) (sibling tree under `solutions_accelerators/`).

## Progress (recent)

- README links to this plan and [`docs/showcase/OPERATIONS.md`](../docs/showcase/OPERATIONS.md).
- OPERATIONS expanded: env table, `databricks warehouses list`, `AGENTBENCH_JUDGE_ENDPOINT`.
- **A-02 LangGraph:** `teaching_guidance_skill()` + `guidance_skill` node runs before `query_parser`; `invoke()` returns `guidance`; deterministic hints for clinical schema (see `agents/langgraph_agent/agent.py`).

## Goals (recap)

- Showcase-quality AgentBench: **registry**, **deploy**, **E02 benchmark**, **MLflow links**, **ops** (warehouse, jobs-only deploy).
- Optional: **LangGraph skill** in **this** repo’s packaged agents (`agents/langgraph_agent/`, `notebooks/agents/A02_langgraph_agent.py`)—not dbxmetagen `deep_analysis`.

## Priority: retrieval comparison (highest value)

Goal: **apples-to-apples** contrasts between retrieval architectures, not noisy cross-category rankings.

### 1. Compare within scorer-compatible cohorts

[`APPROACH_SCORER_MAP`](file:///Users/eli.swanson/Projects/solutions_accelerators/hackathons/parallel_workers/backend/scorers/registry.py) differs by `short_id`. **Do not** interpret “winner” across R01 vs R02 on `RetrievalGroundedness` — R01 has **no** retrieval scorers (CORE only).

| Cohort | Approaches | What you’re isolating |
|--------|------------|-------------------------|
| **Retrieval + domain** | R02, R04, R05, R08 | `RetrievalGroundedness`, `RetrievalRelevance`, plus correctness; R02 adds `clinical_precision`, `citation_accuracy` (richest pure-RAG signal). |
| **Retrieval + tools** | R06, R09 | Adds `ToolCallCorrectness` / `ToolCallEfficiency` where relevant — UC-functions and enriched-Genie patterns. |
| **SQL-centric** | R03, R07 | `sql_correctness` — structured tiers (L1/L2) dominate; weak for L3/L4 narrative. |
| **Agents (baseline)** | A01–A07 | Full stack including tools + retrieval + domain — compare to **R04/R09** when asking “is the agent worth the complexity?” |

**Practical slice:** Run E02 on **`R02,R04,R09`** first (simple RAG → Genie+RAG fusion → enriched Genie). That triplet matches the teaching arc in [`approach.py`](file:///Users/eli.swanson/Projects/solutions_accelerators/hackathons/parallel_workers/backend/models/approach.py) and uses overlapping retrieval metrics.

**Showcase pair (already in default deploy):** **`R02` vs `A02`** — same workspace endpoints, different architecture (vector RAG vs LangGraph + tools). Both get retrieval + domain scorers in the map; compare **latency / tool rounds** via E03 Pareto, not only mean Correctness.

### 2. Deploy what you benchmark

[`resources/variables.yml`](../resources/variables.yml) `deploy_approaches` default is **`R01,R02,R03,R04,R09,A01,A02,A04`** — the **R02/R04/R09** retrieval triplet and **R02 vs A02** showcase are included. Add **R05–R08, R06** when you need those teaching notebooks deployed; trim the list if you want a smaller endpoint footprint.

### 3. Stratify eval tiers (dataset)

[`04_eval_dataset.py`](../notebooks/00_setup/04_eval_dataset.py): **L3** = unstructured RAG; **L4** = hybrid SQL + narrative. Retrieval differences show up most in **L3/L4**; L1/L2 often favor SQL-heavy approaches. For “retrieval quality,” report or filter **by tier** (E02 / `benchmark_results` downstream), not only a single global mean.

### 4. Lock evaluation conditions

- **Judge:** fixed `AGENTBENCH_JUDGE_ENDPOINT` across approaches in a run ([`docs/showcase/OPERATIONS.md`](../docs/showcase/OPERATIONS.md)).
- **Dataset version:** same `eval_dataset_v1` snapshot / catalog for all approaches in a comparison batch.
- **Lineage:** E02 already stresses run id + git SHA — keep that in manifests when presenting Pareto or “who won.”

### 5. Teaching / rubric alignment

Keep [`notebooks/evals/E01_scorer_definitions.py`](../notebooks/evals/E01_scorer_definitions.py) aligned with [`backend/scorers/registry.py`](../backend/scorers/registry.py) when you tune judges or add scorers — avoids “API says one thing, notebook teaches another.”

### 6. Analyze, don’t stop at E02

[`notebooks/evals/E03_analyze_results.py`](../notebooks/evals/E03_analyze_results.py) turns raw `benchmark_results` into **Pareto** (quality vs latency, vs tokens, and vs estimated USD when present) and **tier** views. High-quality retrieval comparison needs **both** a fair E02 batch **and** E03 (or equivalent SQL) so one lucky outlier doesn’t pick the “winner.” **E-02** persists **`latency_ms`**, **`token_count`**, and optional **`estimated_cost_usd`** (from per-1k USD widgets; split input/output rates when the serving response includes prompt/completion token counts). Compare runs using the same pricing assumptions.

### 7. Quick-test presets (implemented)

[`E02_run_full_benchmark.py`](../notebooks/evals/E02_run_full_benchmark.py) widget **`quick_test_preset`**: **`default`** = `R02,A02,R03` (smoke); **`retrieval_triplet`** = `R02,R04,R09` when `mode=quick_test` and `approaches` is blank. **`deploy_approaches`** default in [`variables.yml`](../resources/variables.yml) includes **R04,R09** so endpoints exist for E02 and playground.

## Near-term checklist (ordered)

1. **Retrieval triplet** — Deploy + E02 on **R02, R04, R09** (full or small-N); stratify **L3/L4** when interpreting.
2. **R02 vs A02** — Same eval batch; use E03 for Pareto / latency vs score ([`E03_analyze_results.py`](../notebooks/evals/E03_analyze_results.py)).
3. **Ops** — `sql_warehouse_id`, `DATABRICKS_HOST`; [`docs/showcase/OPERATIONS.md`](../docs/showcase/OPERATIONS.md).
4. **Registry** — `deploy_specs()` + [`06_deploy_endpoints.py`](../notebooks/00_setup/06_deploy_endpoints.py); confirm [`deploy_approaches`](../resources/variables.yml) includes the approaches you benchmark (default already has **R04, R09**).
5. **Benchmarks** — E02 + [`get_scorers`](../backend/scorers/registry.py); **E03** for comparison charts; document cohort + tier in run notes.
6. **UI** — Playground presets for **R02 vs R04 vs R09** and **R02 vs A02**; MLflow link [`GET /api/config/mlflow`](../backend/routers/config.py).
7. **Tests** — `pytest tests/ -v` after registry/API changes.

## Optional LangGraph skill (here)

- Implement or extend under [`agents/langgraph_agent/`](../agents/langgraph_agent/) with a **named skill** (tool or subgraph node) that composes with existing retrieval notebooks (R-series) as in [`roadmaps/PHASE_2_AGENT_NOTEBOOKS.md`](PHASE_2_AGENT_NOTEBOOKS.md).
- Register approach in `Approach` + scorers per [`docs/showcase/EXTEND_AGENTBENCH.md`](../docs/showcase/EXTEND_AGENTBENCH.md).

## Phase C backlog (when time allows)

- Rich trace tags; E01 vs registry dedup; fill [`docs/showcase/CUSTOMER_ARCHITECTURE_MATRIX.md`](../docs/showcase/CUSTOMER_ARCHITECTURE_MATRIX.md); GEPA/regression; MAS polish per [`PHASE_4_MAS_KA_POLISH.md`](PHASE_4_MAS_KA_POLISH.md).

## Cross-repo

- **dbxmetagen** Genie E2E / dashboard agents: do **not** block AgentBench on those; use the handoff doc above when prioritizing product work in dbxmetagen.
