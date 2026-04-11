# AgentBench — 90-minute workshop script

## Setup (before participants arrive)

1. Deploy bundle to a clean catalog/schema or confirm existing AgentBench UC assets.
2. Run setup job chain: data generation → indexes → Genie → eval dataset → deploy endpoints for `R01,R02,R03,A01,A02,A04` (see `resources/variables.yml` `deploy_approaches`).
3. Open the App URL; confirm **Playground** loads approaches from `/api/approaches`.

## Part 1 — Story (10 min)

- One synthetic clinical-trial lakehouse; many architectures; **same** eval questions and MLflow scorers.
- Tie to Databricks: UC + Vector Search + Genie + Model Serving + MLflow GenAI evaluation + traces.

## Part 2 — Live Playground (20 min)

1. Open **Playground**, choose preset **Vector RAG vs LangGraph**.
2. Run the sample question; compare answers and trace links.
3. Ask: *Where would pure SQL (Genie) win? Where would protocol text (RAG) win?*

## Part 3 — Benchmarks (25 min)

1. Open **Benchmark**; show radar / heatmap when E-02 or API benchmark has run.
2. Open MLflow experiment link (footer) for E-02 parent run: `judge_model`, `scorer_manifest`, `dataset_hash`.
3. Optional: trigger **Run Benchmark** from the UI for two approaches (timeboxed).

## Part 4 — Architecture choice (20 min)

- Walk through `docs/showcase/CUSTOMER_ARCHITECTURE_MATRIX.md` (fill in your latest scores).
- Close with: *measure on your data with the same scorers, then decide.*

## Takeaways

- **Retrieval vs agent** is not dogma — it is measurable tradeoffs on fixed tiers (L1–L4).
- **MLflow** is the evidence layer for customer conversations, not screenshots.
