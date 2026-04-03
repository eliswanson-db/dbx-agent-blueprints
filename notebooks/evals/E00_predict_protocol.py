# Databricks notebook source
# MAGIC %md
# MAGIC # E-00: Shared Predict Protocol
# MAGIC
# MAGIC This notebook defines the **standardized output contract** for all retrieval and agent `predict_fn`s.
# MAGIC Every approach notebook `%run`s this file and wraps its core logic with `make_predict_fn`, which:
# MAGIC
# MAGIC 1. Returns a **`BenchmarkPrediction`** dataclass (answer, retrieved_context, tool_calls, sql_generated, latency, tokens)
# MAGIC 2. Auto-starts an **MLflow span** tagged with the `approach_id`
# MAGIC 3. Captures **timing** (token counts are populated by the approach function itself)
# MAGIC 4. Ensures downstream scorers receive populated (or None) fields regardless of approach type
# MAGIC
# MAGIC **Usage in retrieval notebooks:**
# MAGIC ```python
# MAGIC %run ../evals/E00_predict_protocol
# MAGIC
# MAGIC def _my_approach(question: str) -> BenchmarkPrediction:
# MAGIC     ...
# MAGIC     return BenchmarkPrediction(answer=..., retrieved_context=[...])
# MAGIC
# MAGIC predict_fn = make_predict_fn(_my_approach, "R02")
# MAGIC ```

# COMMAND ----------

from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import mlflow


@dataclass
class BenchmarkPrediction:
    """Standardized output from any retrieval or agent predict_fn."""

    answer: str = ""
    retrieved_context: list[str] | None = None
    tool_calls: list[dict] | None = None
    sql_generated: str | None = None
    latency_ms: float = 0.0
    token_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def to_eval_row(self) -> dict:
        """Format for mlflow.genai.evaluate() predictions column."""
        row = {"answer": self.answer}
        if self.retrieved_context is not None:
            row["retrieved_context"] = self.retrieved_context
        if self.tool_calls is not None:
            row["tool_calls"] = self.tool_calls
        if self.sql_generated is not None:
            row["sql_generated"] = self.sql_generated
        return row


def make_predict_fn(approach_fn, approach_id: str):
    """Wrap an approach function to return BenchmarkPrediction with auto-tracing.

    The wrapped function accepts a question string and returns a dict suitable for
    mlflow.genai.evaluate(). An MLflow span is created for each call, tagged with
    the approach_id, and latency is recorded. Token counts are preserved from
    whatever the approach_fn sets on BenchmarkPrediction.token_count.

    Args:
        approach_fn: Callable(question: str) -> BenchmarkPrediction
        approach_id: e.g. "R02", "A01"
    """

    @mlflow.trace(name=f"predict_{approach_id}", span_type="CHAIN")
    def wrapped(inputs) -> dict:
        question = inputs["question"] if isinstance(inputs, dict) else str(inputs)
        span = mlflow.get_current_active_span()
        if span:
            span.set_attributes({"approach_id": approach_id})

        t0 = time.perf_counter()
        result = approach_fn(question)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if not isinstance(result, BenchmarkPrediction):
            result = BenchmarkPrediction(answer=str(result))

        result.latency_ms = elapsed_ms

        if span:
            span.set_attributes({
                "latency_ms": result.latency_ms,
                "token_count": result.token_count,
                "has_context": result.retrieved_context is not None,
                "has_tool_calls": result.tool_calls is not None,
                "has_sql": result.sql_generated is not None,
            })

        return result.to_eval_row()

    wrapped.__name__ = f"predict_{approach_id}"
    wrapped.__qualname__ = f"predict_{approach_id}"
    return wrapped

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC - **Shared output contract prevents scorer type errors.** Without `BenchmarkPrediction`, each of the 16 approaches would return ad-hoc dicts with inconsistent keys. Scorers expecting `retrieved_context` would crash on approaches that call it `context_docs`, silently producing NaN scores.
# MAGIC - **Latency includes network overhead**, not just LLM inference. When comparing retrieval (local embedding lookup) vs. agent (multi-hop endpoint calls), the gap you see in `latency_ms` reflects real user-perceived delay -- which is the right thing to measure for product decisions, but the wrong thing to measure for model-only benchmarks.
# MAGIC - **`token_count` is approach-reported, not validated** -- a trust boundary. An approach could undercount (omit system prompt tokens) or overcount (double-count cached context). For cost attribution, validate against the serving endpoint's billing API; treat `token_count` here as a diagnostic hint.
