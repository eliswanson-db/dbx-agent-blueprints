# Phase 1 — Retrieval notebooks (R-01 through R-09)

Detailed implementation guide. Say **“implement Phase 1”** to flesh out all nine retrieval approach notebooks with working pipelines, failure demos, and shared evaluation.

---

## Objective

Implement **all nine** retrieval notebooks (**R-01** … **R-09**). Each notebook must:

1. Accept a **user question** (and/or batch over the eval dataset).
2. **Retrieve** context via the pattern’s mechanism (SQL, vector search, Genie, UC functions, etc.).
3. **Generate** an answer (typically via a **model serving** LLM).
4. Run **evaluation** (`mlflow.genai.evaluate`) using the **shared scorer suite** from E-01.

Notebook paths (repo root: `parallel_workers/`):

| ID | File |
|----|------|
| R-01 | `notebooks/retrieval/R01_prompt_stuffing.py` |
| R-02 | `notebooks/retrieval/R02_simple_rag.py` |
| R-03 | `notebooks/retrieval/R03_genie_tool.py` |
| R-04 | `notebooks/retrieval/R04_genie_plus_rag.py` |
| R-05 | `notebooks/retrieval/R05_parallel_vs_sequential.py` |
| R-06 | `notebooks/retrieval/R06_uc_functions_rag.py` |
| R-07 | `notebooks/retrieval/R07_custom_sql_writer.py` |
| R-08 | `notebooks/retrieval/R08_planning_vs_retrieval.py` |
| R-09 | `notebooks/retrieval/R09_enriched_genie.py` |

Legacy reference implementations live under **`legacy/`** (see per-notebook section).

---

## Prerequisites

- **Phase 0 complete:** six Delta tables, four vector indexes (synced), two Genie spaces (UI + API verified), eight UC functions, **`eval_dataset_v1`** with 200 rows.
- **Model serving endpoint** for chat/completions (default name used across AgentBench docs: **`databricks-claude-sonnet-4-5`**). Configure via widget or constant in each notebook.
- **MLflow** tracking reachable from the cluster (for `mlflow.genai.evaluate` and traces).
- **Predict protocol:** `notebooks/evals/E00_predict_protocol.py` exports **`BenchmarkPrediction`** dataclass and **`make_predict_fn`** wrapper. Import via `%run`. All approach `predict_fn`s must return `BenchmarkPrediction` for standardized tracing and scorer compatibility.
- **Shared scorers:** `notebooks/evals/E01_scorer_definitions.py` exports **`get_scorers(approach_id)`** — returns only the scorer subset applicable to each approach (core, retrieval, tool, SQL, domain). Custom scorers include full grading rubrics and a configurable judge model.
- **Benchmark runner (optional cross-check):** `notebooks/evals/E02_run_full_benchmark.py` — use to compare approaches once individual notebooks are stable.

---

## Shared implementation contract

For **each** R-0x notebook, implement:

1. **`%run ../evals/E00_predict_protocol`** — import `BenchmarkPrediction` and `make_predict_fn`.
2. **Core approach function** — `def _my_approach(question: str) -> BenchmarkPrediction:` that populates `answer`, and optionally `retrieved_context`, `tool_calls`, `sql_generated`, `token_count`.
3. **Wrap with `make_predict_fn`:** `predict_fn = make_predict_fn(_my_approach, "R0x")` — auto-traces, times, and formats output for `mlflow.genai.evaluate`.
4. **Tracing:** MLflow GenAI tracing is auto-enabled by `make_predict_fn`; add additional `@mlflow.trace` decorators for sub-steps (retrieval, LLM call) as needed.
5. **Failure mode demo cell:** one **concrete question** (see per-notebook) where the approach **breaks or degrades**; print model output + short commentary.
6. **Eval cell:** `mlflow.genai.evaluate(data=..., predict_fn=predict_fn, scorers=get_scorers("R0x"))` — uses the per-approach scorer subset from E-01. Import via `%run ../evals/E01_scorer_definitions`.
7. **Widgets** aligned with Phase 0: `catalog`, `schema`, plus approach-specific widgets (`vs_endpoint`, Genie space IDs, warehouse ID, etc.).

**Dataset wiring:** Load eval examples from Delta `SELECT * FROM {catalog}.evals.eval_dataset_v1` or from an MLflow dataset URI if Phase 0 registered one. Map columns to what `predict_fn` expects (`question`, `question_id`, `tier`, `expected_facts`, …).

---

## Per-notebook implementation spec

### R-01: Prompt stuffing — `R01_prompt_stuffing.py`

| | |
|--|--|
| **Core pattern** | Query **`trials`** + **`adverse_events`** (and joins as needed) with **filters** derived from the question; **materialize all matching rows** into the prompt context. |
| **Key imports** | `databricks.sdk` (SQL / statement execution or warehouse client as you standardize), **`mlflow`** |
| **Steps** | (1) Parse question → SQL filters (LLM or rules). (2) Run SQL → fetch rows. (3) Format rows as **dense text** (CSV-like or bullet blocks). (4) Stuff into **system** (or user) prompt. (5) Call **LLM endpoint**; return final answer. |
| **Failure mode (demo)** | Ask about **all Phase III trials** (or another **wide** filter) → **context window overflow**, truncation, or **quality collapse** (hallucinated synthesis). |
| **Eval** | **`Correctness`** + **cost / token** tracking (log params or custom logging); optionally **Safety** if answers drift clinically. |
| **Legacy** | No direct legacy file — **greenfield** from SQL + endpoint patterns in this repo’s setup notebooks. |

---

### R-02: Simple RAG — `R02_simple_rag.py`

| | |
|--|--|
| **Core pattern** | Embed question → **`similarity_search`** against **`vs_protocols_dense`** → top-k chunks → synthesis LLM. |
| **Key imports** | `databricks-vectorsearch`, `databricks-langchain`, **`mlflow`**, **`langgraph`** (for graph-style RAG if matching legacy pedagogy) |
| **Steps** | (1) Build **`VectorSearchRetriever`** (or direct `VectorSearchClient`) for **`vs_protocols_dense`**. (2) Retrieve **top-5** chunks. (3) Build prompt with **citations** (chunk id / source metadata). (4) LLM synthesis. (5) Return answer + **chunk references**. |
| **Failure mode (demo)** | **Numerical / structured** question, e.g. *“What is the Grade 3+ AE rate for trial NCT…?”* — RAG over protocol **narrative** often **cannot** produce the exact aggregate; shows **RetrievalRelevance** / **Correctness** gap. |
| **Eval** | **`RetrievalGroundedness`**, **`RetrievalRelevance`**, **`Correctness`**. |
| **Legacy** | **`legacy/02a_simple_rag.py`** — `VectorSearchRetriever` + LangGraph RAG pattern. |

---

### R-03: Genie tool — `R03_genie_tool.py`

| | |
|--|--|
| **Core pattern** | Route question to **`genie_trials_analytics`** via **Genie Conversation API** (`databricks.sdk`). |
| **Key imports** | **`databricks.sdk`** (Genie client + workspace config) |
| **Steps** | (1) Start conversation / post message with question. (2) **Poll** until terminal state. (3) Extract **SQL + result set / narrative** from response payload. (4) Format as agent answer (tabular + short summary). |
| **Failure mode (demo)** | Question requiring **unstructured protocol rationale** (e.g. *“Why was the eligibility criterion for brain mets amended?”*) — Genie is **SQL-centric**; may fail or answer superficially without **`rationale_text`**. |
| **Eval** | **`ToolCallCorrectness`** (if modeled as tool), **`Correctness`** on **L1/L2** structured questions; use **`sql_correctness`** from E-01 when gold SQL exists. |
| **Legacy** | **`legacy/03_context_for_genie.py`** — Genie API **polling** and response handling. |

---

### R-04: Genie + RAG fusion — `R04_genie_plus_rag.py`

| | |
|--|--|
| **Core pattern** | **Parallel routes:** Genie for **structured** aggregates + vector search for **unstructured** protocol text → **single synthesis** LLM call merging both. |
| **Key imports** | `databricks.sdk`, `databricks-vectorsearch`, `mlflow` |
| **Steps** | (1) **Classify** question into structured vs unstructured sub-parts (LLM or heuristics). (2) **Genie** query for structured part. (3) **Vector search** (e.g. dense or hybrid index) for unstructured part. (4) Merge in **synthesis prompt** with clear sections. (5) Final answer with **dual provenance**. |
| **Failure mode (demo)** | **Contradiction** between Genie SQL result and RAG snippet (e.g. trial counts vs amendment text implying different criteria) → synthesis **picks wrong side** or hedges badly — log for **`Correctness`** / **`RetrievalGroundedness`**. |
| **Eval** | **`Correctness`**, **`RetrievalGroundedness`**, **`sql_correctness`** where applicable. |
| **Legacy** | **`legacy/03_context_for_genie.py`** — multi-route / context assembly patterns. |

---

### R-05: Parallel vs sequential — `R05_parallel_vs_sequential.py`

| | |
|--|--|
| **Core pattern** | Implement **two** pipelines on the **same** questions: **A Sequential** — Genie first → use result to **refine RAG query** → synthesize. **B Parallel** — `asyncio.gather(genie_call, rag_call)` → merge. |
| **Key imports** | `asyncio`, `databricks.sdk`, vector search client, `mlflow` |
| **Steps** | (1) Implement **sequential** pipeline with explicit intermediate artifact (e.g. trial ids, filters). (2) Implement **parallel** pipeline. (3) Run both on a **fixed question set** (eval subset). (4) Measure **latency** (p50/p95) and **Correctness** (or tier accuracy). (5) **Pareto-style** plot: latency vs score. |
| **Key insight** | Sequential can **condition** retrieval on SQL findings; parallel can **miss** dependencies that sequential exposes. |
| **Failure mode (demo)** | Question where **Genie output** should **narrow** corpus (specific trial amendment) — parallel RAG may retrieve **generic** chunks; sequential wins. |
| **Eval** | Same scorers for both arms; compare **distributions**, not single scores. |
| **Legacy** | **`legacy/02b_parallel_rag.py`** — parallel orchestration / send-based patterns. |

---

### R-06: UC functions + RAG — `R06_uc_functions_rag.py`

| | |
|--|--|
| **Core pattern** | LLM **chooses** one or more **UC Python functions** (from Phase 0), executes via `SELECT ... function(...)`, then **optionally** augments with **vector search**, then synthesizes. |
| **Key imports** | `databricks.sdk` or Spark SQL, `mlflow`, vector search |
| **Steps** | (1) Inject **function signatures + COMMENTs** (from catalog or hand-maintained list) into tool schema. (2) LLM emits **function name + args** (ReAct-style or JSON tool call). (3) Execute **read-only** function calls; parse JSON results. (4) Optional **RAG** with enriched query (e.g. include `trial_id` from tool output). (5) Synthesize answer **grounded** in tool JSON + chunks. |
| **Failure mode (demo)** | LLM calls **redundant** functions (e.g. `get_ae_summary` twice) or **wrong** function due to **ambiguous docstrings** — surface via **`ToolCallEfficiency`** / **`ToolCallCorrectness`**. |
| **Eval** | **`ToolCallCorrectness`**, **`ToolCallEfficiency`**, **`Correctness`**. |

**UC functions to expose (Phase 0):** `get_ae_summary`, `get_patient_cohort`, `get_lab_trends`, `get_site_performance`, `search_protocol_amendments`, `get_survival_stats`, `compare_arms`, `get_enrollment_funnel`.

---

### R-07: Custom SQL writer — `R07_custom_sql_writer.py`

| | |
|--|--|
| **Core pattern** | LLM **writes SQL** against UC tables; execute via **statement execution API** (warehouse); format result as natural language. |
| **Key imports** | `databricks.sdk`, `mlflow` |
| **Steps** | (1) Provide **compact schema** (columns + types) for six tables. (2) LLM generates **SELECT** (or read-only CTE chain). (3) **Validate** SQL: block **write** DDL/DML. (4) Execute; capture result grid. (5) LLM or template **formats** answer. |
| **Failure mode (demo)** | **Semantically wrong** but **syntactically valid** SQL (wrong join key, wrong filter) → confident wrong numbers — highlight with **`sql_correctness`** / **`Correctness`**. |
| **Safety** | Reject any statement containing (case-insensitive) `INSERT`, `UPDATE`, `DELETE`, `MERGE`, `DROP`, `ALTER`, `CREATE`, `TRUNCATE`, `GRANT`, `REVOKE`, etc.; allow only `SELECT` / `WITH` read paths. |
| **Eval** | **`sql_correctness`**, **`Correctness`**, **`Safety`**. |

---

### R-08: Planning vs retrieval ordering — `R08_planning_vs_retrieval.py`

| | |
|--|--|
| **Core pattern** | **Two** strategies: **Plan-first** — emit **retrieval plan JSON** (steps, sources) → execute in order. **Retrieve-first** — **broad RAG sweep** → use hits to **refine plan** → targeted follow-up (SQL / VS / UC). |
| **Key imports** | `mlflow`, LangGraph optional, vector search, SDK |
| **Key insight** | Plan-first excels on **well-specified** questions; retrieve-first on **vague** questions where the model must **discover** entities first. |
| **Steps** | (1) Implement plan-first agent loop with validated JSON schema. (2) Implement retrieve-first loop. (3) Run **both** on **L1–L4** slices separately. (4) Tabulate **tier × strategy** performance — expect **crossover** (performance gap reversal). |
| **Failure mode (demo)** | **Vague** L4 question breaks plan-first (underspecified plan); **narrow** L1 question makes retrieve-first wasteful or noisy. |
| **Eval** | **`Correctness`**, **`RetrievalRelevance`**, **`ToolCallEfficiency`** (if tools used in plan steps). |

---

### R-09: Enriched Genie — `R09_enriched_genie.py`

| | |
|--|--|
| **Core pattern** | **UC functions** pull **structured** cohort / safety summaries → **RAG** pulls **protocol** context → both packaged into Genie **instructions** (or a prefixed user message) → **Genie** generates final SQL-backed answer where possible. |
| **Key imports** | `databricks.sdk`, vector search, Spark / SQL for UC function calls |
| **Steps** | (1) Run **selected UC functions** based on question (rules or LLM). (2) **RAG** top-k from protocol index. (3) **Compose** “context block” for Genie (facts + excerpts). (4) Call Genie API with **enriched instruction** + question. (5) Return Genie output + cite structured + RAG sources. |
| **Failure mode (demo)** | **Conflicting** enriched context (function JSON says one count, RAG snippet implies another) → Genie **overfits** to one source — track with **`Correctness`** / **`citation_accuracy`**. |
| **Legacy** | **`legacy/03_context_for_genie.py`** — **context enrichment** ahead of Genie. |

---

## Testing guidance (after each notebook)

1. **Spot-check** **10 questions** from `eval_dataset_v1` — **mix tiers** (e.g. 3×L1, 3×L2, 2×L3, 2×L4). Log question_id, tier, pass/fail, and note retrieval source.
2. Run **`E02_run_full_benchmark.py`** (or a **thin wrapper**) for **this approach only** if E-02 supports single-approach mode; otherwise run **`mlflow.genai.evaluate`** inside the notebook with the same scorer list as E-02 will use.
3. Open **MLflow traces** for 2–3 examples: confirm **retrieval**, **tool**, and **LLM** spans exist; no silent exceptions swallowed.

---

## Dependency graph (conceptual)

```mermaid
flowchart LR
  P0[Phase 0 assets]
  P0 --> R01
  P0 --> R02
  P0 --> R03
  P0 --> R04
  P0 --> R05
  P0 --> R06
  P0 --> R07
  P0 --> R08
  P0 --> R09
  E00[E00 BenchmarkPrediction + make_predict_fn]
  E00 --> R01
  E00 --> R02
  E00 --> R03
  E00 --> R04
  E00 --> R05
  E00 --> R06
  E00 --> R07
  E00 --> R08
  E00 --> R09
  E01["E01 get_scorers(approach_id)"]
  E01 --> R01
  E01 --> R02
  E01 --> R03
  E01 --> R04
  E01 --> R05
  E01 --> R06
  E01 --> R07
  E01 --> R08
  E01 --> R09
```

---

## Cursor prompt (paste as-is)

```
Implement Phase 1 of AgentBench: flesh out all 9 retrieval notebooks (R-01 through R-09) with working code. Each notebook should: (1) implement the retrieval pattern described in its conceptual framing, (2) include a failure mode demo with a specific question that breaks the approach, (3) run mlflow.genai.evaluate() against the eval dataset with the shared scorer suite. Use the legacy code in legacy/ for reusable patterns where noted. Test each with a 10-question spot-check before moving to the next.
```

---

## See also

- **Phase 0:** `roadmaps/PHASE_0_DATA_FOUNDATION.md`
- **Predict protocol:** `notebooks/evals/E00_predict_protocol.py`
- **Scorers:** `notebooks/evals/E01_scorer_definitions.py`
- **Full benchmark:** `notebooks/evals/E02_run_full_benchmark.py`
- **Legacy patterns:** `legacy/02a_simple_rag.py`, `legacy/02b_parallel_rag.py`, `legacy/03_context_for_genie.py`
