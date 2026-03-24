# Phase 3 — React + FastAPI web application (Databricks Apps)

Detailed implementation guide for the **AgentBench** full-stack app: benchmark dashboard, interactive playground, approach explorer, eval dataset manager, and trace viewer. Backend and frontend scaffolds already exist under **`backend/`** and **`frontend/`**.

---

## Objective

Build the **React + FastAPI** web application and **deploy to Databricks Apps**. The app provides:

- **Benchmark dashboard** — aggregate scores, latency, cost views.
- **Interactive playground** — multi-approach comparison.
- **Approach explorer** — catalog of all approaches with links and actions.
- **Eval dataset manager** — browse and export eval questions.
- **Trace viewer** — list and drill into MLflow traces.

---

## Prerequisites

- **Phases 0–2** complete: data foundation + **at least a few** approaches deployed to endpoints (enough to exercise `/api/chat` and traces).
- **Backend scaffold** in **`backend/`** with working stubs — each section below **extends** it.
- **Frontend scaffold** in **`frontend/`** with working stubs — each page below **implements** real UI and data.

---

## Backend implementation

### `backend/services/databricks_client.py` — mostly complete

- Add **connection pooling** or **retry** logic for **Statement Execution API**.
- Add **`get_table_schema(table_name)`** helper for SQL-writer approaches.

### `backend/services/genie_client.py` — mostly complete

- Add **robust error handling** for Genie API **timeouts**.
- **Parse** Genie response structure: extract **SQL**, **result tables**, **narrative** text.
- Add **caching** for repeated queries (TTL / key by normalized question as appropriate).

### `backend/services/mlflow_client.py` — needs work

- Implement **`search_traces()`** with proper **experiment** lookup.
- Add **`get_trace_spans()`** for detailed **span-level** data.
- Implement **`get_experiment_metrics()`** for **dashboard** aggregations.

### `backend/routers/benchmark.py` — needs work

- Implement **`_run_benchmark_job()`** to actually call **`mlflow.genai.evaluate`** per approach.
- Add **WebSocket** or **SSE** for **real-time** job progress.
- Write results to **`agentbench.evals.benchmark_results`** Delta table.

### `backend/routers/chat.py` — mostly complete

- Add **`trace_id`** extraction from Databricks endpoint **response metadata**.
- Add **fallback** for approaches that are **not deployed** yet (clear error / degraded mode).

---

## Frontend implementation

Scaffold pages become **production** UIs with **TanStack Query**, shared components, and APIs below.

### Benchmark dashboard — `src/pages/Benchmark.tsx`

- **Radar chart:** approach scores across **6** metrics — use **recharts** `RadarChart`.
- **Heatmap:** approach × tier × score — use **`ScoreHeatmap`** component.
- **Scatter plot:** latency vs. correctness **Pareto** frontier.
- **Cost bar chart:** tokens per query by approach.
- **Filters:** approach category, question tier, date range.
- **Data:** `GET /api/benchmark/results` + `GET /api/eval/scores`.

### Interactive playground — `src/pages/Playground.tsx`

- **Approach multi-selector** — select **1–4** approaches to run simultaneously.
- **Question input** — free text or pick from eval dataset.
- **Run** — `POST /api/chat` **per** selected approach.
- **Side-by-side** response cards:
  - Answer text with **diff** highlighting between approaches.
  - **Latency** badge.
  - Expandable **trace viewer** (`TraceViewer` component).
  - **Thumbs up/down** feedback.
- **Data:** `POST /api/chat`, `GET /api/traces/{id}`.

### Approach explorer — `src/pages/Approaches.tsx`

- **Card grid** of all **16** approaches (`ApproachCard` component).
- Each card: name, **category** badge (retrieval / agent), description, **teaching point**.
- **View Notebook** link to Databricks workspace (URL pattern from config).
- **Run This Approach** — fires **single** eval (or queues benchmark slice).
- **Filter** by category.

### Eval dataset manager — `src/pages/EvalDataset.tsx`

- **Tier** filter tabs: L1, L2, L3, L4, All.
- **Sortable** table: `question_id`, `question`, `tier`, `expected_facts`, `source_tables`.
- **Expandable** row details with `ground_truth_sql`.
- **Export CSV** button.

### Trace viewer — `src/pages/Traces.tsx`

- **Time-ordered** trace list with filters (approach, tier, pass/fail).
- **Search** by trace ID.
- **Full trace detail:** input → tool calls → synthesis → output.
- **Link** to MLflow experiment UI.

---

## API contract summary

| Method | Endpoint | Request | Response |
|--------|----------|---------|----------|
| POST | `/api/chat` | `{ question, approach }` | `{ answer, trace_id, latency_ms }` |
| POST | `/api/benchmark/run` | `{ approaches[], dataset_version }` | `{ job_id, status }` |
| GET | `/api/benchmark/status/{id}` | — | `{ job_id, status, progress }` |
| GET | `/api/benchmark/results` | `?run_id` | `[{ approach, tier, scorer, score }]` |
| GET | `/api/traces` | `?approach&tier&status` | `[{ trace_id, approach, status }]` |
| GET | `/api/traces/{id}` | — | Full trace detail object |
| GET | `/api/eval/dataset` | `?tier&limit` | `[{ question_id, question, tier, ... }]` |
| GET | `/api/eval/scores` | `?approach&tier` | `[{ approach, tier, scorer, score }]` |

Align query parameter names and response shapes with existing **`backend/`** routers; extend types in OpenAPI / frontend clients as needed.

---

## Deployment

1. **Build frontend:** `cd frontend && npm run build`
2. **Verify** static assets in **`frontend/dist/`**
3. **Deploy** via DAB: `databricks bundle deploy -t dev` (or your target)
4. **FastAPI** serves the React build from **`/frontend/dist`** (static mount as already designed in scaffold)

**Local dev:** `uvicorn backend.main:app` (with env pointing at Databricks / MLflow as required).

---

## Cursor prompt

> Implement Phase 3 of AgentBench: flesh out the React + FastAPI application. Backend: implement the benchmark job runner, enhance MLflow trace retrieval, add robust error handling. Frontend: implement all 5 pages with real data fetching via TanStack Query, recharts visualizations for the benchmark dashboard, and the interactive playground with side-by-side comparison. Build and verify the frontend compiles. Test locally with `uvicorn backend.main:app`.
