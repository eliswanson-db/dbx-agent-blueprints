# Databricks notebook source
# MAGIC %md
# MAGIC # E-00: Shared Predict Protocol
# MAGIC
# MAGIC This notebook defines the **standardized output contract** for all retrieval and agent `predict_fn`s.
# MAGIC Every approach notebook `%run`s this file and wraps its core logic with `make_predict_fn`, which:
# MAGIC
# MAGIC 1. Returns a **`BenchmarkPrediction`** dataclass (answer, retrieved_context, tool_calls, sql_generated, latency, tokens)
# MAGIC 2. Captures **timing** (token counts are populated by the approach function itself)
# MAGIC 3. Ensures downstream scorers receive populated (or None) fields regardless of approach type
# MAGIC
# MAGIC **No MLflow tracing in the wrapper** — `@mlflow.trace`, `start_span`, and similar generator-based hooks interact badly with `mlflow.genai.evaluate`'s validation path (`RuntimeError: generator didn't stop after throw()`). Per-call spans come from `genai.evaluate` / nested runs instead.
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


def _coerce_question(question) -> str:
    """Normalize to question text; supports MLflow 3 kwargs (`question` str) and legacy dict."""
    if isinstance(question, dict):
        return str(question.get("question", "") or "")
    return str(question)


def _emit_retriever_span(retrieved_context):
    """Create a RETRIEVER span so RetrievalGroundedness / RetrievalRelevance scorers work.

    Must be called inside a prediction context (i.e. during genai.evaluate's predict_fn call).
    Safe when MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION=true.
    """
    try:
        import mlflow
        from mlflow.entities.span import SpanType
        chunks = [
            c if isinstance(c, dict) and "page_content" in c else {"page_content": str(c), "metadata": {}}
            for c in retrieved_context if c is not None
        ]
        if chunks:
            with mlflow.start_span(name="retrieval", span_type=SpanType.RETRIEVER) as rspan:
                rspan.set_outputs(chunks)
    except Exception:
        pass


def make_predict_fn(approach_fn, approach_id: str):
    """Wrap an approach function for ``mlflow.genai.evaluate()``.

    Returns a **plain answer string** (not a dict) so built-in scorers
    (Correctness, Safety, RelevanceToQuery, etc.) receive parseable outputs.
    When the approach includes ``retrieved_context``, a synthetic RETRIEVER span
    is emitted so retrieval scorers can find the chunks.

    Args:
        approach_fn: Callable(question: str) -> BenchmarkPrediction
        approach_id: e.g. "R02", "A01" (used for ``wrapped.__name__`` only)
    """

    def wrapped(question, **_kwargs) -> str:
        q = _coerce_question(question)
        t0 = time.perf_counter()
        result = approach_fn(q)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if not isinstance(result, BenchmarkPrediction):
            result = BenchmarkPrediction(answer=str(result))

        result.latency_ms = elapsed_ms

        if result.retrieved_context:
            _emit_retriever_span(result.retrieved_context)

        print(f"[agentbench] predict_fn returning str ({len(result.answer)} chars)")
        return result.answer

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
