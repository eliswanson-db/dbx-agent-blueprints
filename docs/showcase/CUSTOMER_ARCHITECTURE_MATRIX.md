# Customer architecture matrix (fill in from your workspace)

Use after at least one **E-02** or API benchmark run. Replace the example scores with means from `benchmark_results` or MLflow.

| Pattern | Best for | Risks / cost | Example when it wins | Your mean Correctness (optional) |
|---------|----------|--------------|----------------------|----------------------------------|
| Prompt stuffing (R-01) | Tiny tables | Token cost, context limits | Smoke tests only | |
| Vector RAG (R-02) | Narrative / protocol text | Weak on exact aggregates | L3 protocol questions | |
| Genie tool (R-03) | Counts, joins, governed SQL | Weak on long unstructured text | L1–L2 SQL-heavy | |
| ReAct (A-01) | Multi-tool workflows | Error cascade | Complex tool chains | |
| LangGraph (A-02) | Explicit control flow | Engineering effort | L3–L4 hybrid | |
| Router (A-04) | Latency + routing clarity | Brittle hybrid edges | Clear intent buckets | |

**Databricks mapping:** UC (data + functions) → Vector Search (unstructured) → SQL warehouse + Genie (structured) → Model Serving (agents) → MLflow (eval + traces).
