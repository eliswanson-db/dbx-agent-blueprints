"""Single source of truth for mlflow.genai.evaluate scorers.

The key patches here are ``_apply_exporter_local_cache_patch`` and
``_apply_get_trace_local_cache_patch``.  Together they short-circuit the
Databricks trace backend during ``genai.evaluate``: traces built in-process
are cached locally instead of being sent to the backend (which rejects
them with ``tr-* already exists``), and ``mlflow.get_trace`` serves them
from that cache.  This lets scorers receive fully-formed ``Trace`` objects
without any network interaction.
"""

from __future__ import annotations

import logging
import os
import sys
import types
import uuid
from contextlib import contextmanager
from typing import Any

os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"

import mlflow
import mlflow.models.evaluation.base as _meb

_logger = logging.getLogger(__name__)

# Print at import time so cluster logs confirm the new code loaded.
print(f"[agentbench] registry.py loaded: {__file__} (mlflow {getattr(mlflow, '__version__', '?')})")

# ---------------------------------------------------------------------------
# Local trace cache — the core fix
# ---------------------------------------------------------------------------

_local_eval_trace_cache: dict[str, Any] = {}


def _apply_exporter_local_cache_patch() -> None:
    """During eval, store traces locally instead of sending to the Databricks backend.

    ``MlflowV3SpanExporter._export_traces`` pops the trace from in-memory, sets the
    ``_EVAL_REQUEST_ID_TO_TRACE_ID`` mapping, then calls ``_log_trace``.  If the backend
    rejects the trace (``tr-* already exists``), the trace is lost from both memory and
    the backend, and ``get_trace`` returns None.

    This patch replaces ``_log_trace`` with a local cache write during eval context,
    so the trace survives for ``get_trace`` to find.
    """
    try:
        from mlflow.tracing.export.mlflow_v3 import MlflowV3SpanExporter
    except ImportError as exc:
        print(f"[agentbench] exporter patch: import failed ({exc})")
        return
    try:
        from mlflow.tracing.constant import TraceTagKey
        _eval_tag_key = TraceTagKey.EVAL_REQUEST_ID
    except (ImportError, AttributeError):
        _eval_tag_key = "mlflow.eval.requestId"
    if getattr(MlflowV3SpanExporter, "_agentbench_exporter_cache_patch", False):
        return
    _orig = MlflowV3SpanExporter._log_trace

    def _log_trace_cached(self, trace, prompts=None):
        eval_rid = trace.info.tags.get(_eval_tag_key)
        if eval_rid:
            _local_eval_trace_cache[trace.info.trace_id] = trace
            return
        _orig(self, trace, prompts=prompts)

    MlflowV3SpanExporter._log_trace = _log_trace_cached
    MlflowV3SpanExporter._agentbench_exporter_cache_patch = True
    print("[agentbench] exporter patch applied: _log_trace -> local cache for eval traces")


def _apply_get_trace_local_cache_patch() -> None:
    """Serve ``mlflow.get_trace`` from the local cache before hitting the backend.

    The eval harness calls ``mlflow.get_trace(eval_request_id)`` which maps to a
    ``tr-*`` via ``_EVAL_REQUEST_ID_TO_TRACE_ID``, then queries the backend.  With
    the exporter patch above, the trace never reached the backend, so the backend
    returns NOT_FOUND.  This patch checks the local cache first.
    """
    try:
        import mlflow.tracing.fluent as tf
    except ImportError as exc:
        print(f"[agentbench] get_trace patch: import failed ({exc})")
        return
    if getattr(tf, "_agentbench_get_trace_cache_patch", False):
        return
    _orig = tf.get_trace

    def _get_trace_with_cache(trace_id, silent=False):
        mapped = tf._EVAL_REQUEST_ID_TO_TRACE_ID.get(trace_id) or trace_id
        cached = _local_eval_trace_cache.get(mapped)
        if cached is not None:
            return cached
        return _orig(trace_id, silent=silent)

    tf.get_trace = _get_trace_with_cache
    mlflow.get_trace = _get_trace_with_cache
    tf._agentbench_get_trace_cache_patch = True
    print("[agentbench] get_trace patch applied: local cache -> backend fallback")


# ---------------------------------------------------------------------------
# _RunIdStr — needed for DBR builds where start_run returns a bare string
# ---------------------------------------------------------------------------

class _RunIdStr(str):
    """``str`` (run id) plus ``.info`` / ``.data`` for Databricks harness quirks."""

    def __new__(cls, rid: str, **kwargs):
        return str.__new__(cls, rid)

    def __init__(self, rid: str, *, run=None) -> None:
        object.__setattr__(self, "_run", run)

    @property
    def info(self):
        if self._run is not None:
            return self._run.info
        return types.SimpleNamespace(run_id=str(self))

    @property
    def data(self):
        if self._run is not None:
            return self._run.data
        return types.SimpleNamespace(tags={})


# ---------------------------------------------------------------------------
# Retrieval chunk extraction (for RetrievalGroundedness / RetrievalRelevance)
# ---------------------------------------------------------------------------

def _extract_retrieval_chunks_from_outputs(outputs: Any) -> list[dict[str, Any]]:
    """Normalize ``BenchmarkPrediction.to_eval_row()`` ``retrieved_context`` for MLflow retriever spans."""
    if outputs is None:
        return []
    if isinstance(outputs, dict):
        ctx = outputs.get("retrieved_context")
        if isinstance(ctx, list) and ctx:
            out: list[dict[str, Any]] = []
            for c in ctx:
                if c is None:
                    continue
                if isinstance(c, dict) and "page_content" in c:
                    out.append(c)
                else:
                    out.append({"page_content": str(c), "metadata": {}})
            return out
    return []


def _trace_has_retriever_span(trace) -> bool:
    if trace is None:
        return False
    from mlflow.entities.span import SpanType
    return len(trace.search_spans(span_type=SpanType.RETRIEVER)) > 0


def _build_trace_with_retrieval(eval_item, chunks: list[dict[str, Any]] | None = None) -> Any:
    """Build a minimal trace; add a synthetic RETRIEVER span when ``chunks`` is non-empty.

    Root span outputs use ``eval_item.outputs`` which should already be normalized to
    a plain answer string by the caller.
    """
    from mlflow.entities.span import SpanType
    from mlflow.genai.utils.trace_utils import create_minimal_trace
    from mlflow.pyfunc.context import Context, set_prediction_context

    if not chunks:
        return create_minimal_trace(eval_item)

    eval_item.request_id = str(uuid.uuid4())
    ctx = Context(request_id=eval_item.request_id, is_evaluate=True)
    with set_prediction_context(ctx):
        with mlflow.start_span(name="root_span", span_type=SpanType.CHAIN) as root_span:
            root_span.set_inputs(eval_item.inputs)
            root_span.set_outputs(eval_item.outputs)
            with mlflow.start_span(name="retrieval", span_type=SpanType.RETRIEVER) as rspan:
                rspan.set_outputs(chunks)
        return mlflow.get_trace(eval_item.request_id, silent=True)


# ---------------------------------------------------------------------------
# refresh_mlflow_request_ids — still useful for dataset row IDs
# ---------------------------------------------------------------------------

def refresh_mlflow_request_ids(rows: list[dict], *, run_id: str | None = None) -> list[dict]:
    """Assign a fresh ``request_id`` to every row (in-place).

    Also clears the local trace cache from the previous eval run.
    """
    _local_eval_trace_cache.clear()
    prefix = f"{run_id}-" if run_id else ""
    for row in rows:
        row["request_id"] = f"{prefix}{uuid.uuid4()}"
    return rows


# ---------------------------------------------------------------------------
# MLflow harness patches (DBR compatibility)
# ---------------------------------------------------------------------------

def _apply_mlflow_active_run_str_normalize() -> None:
    """Some DBR builds return a run_id ``str`` from ``active_run()``."""
    try:
        import mlflow.tracking.fluent as fluent
    except ImportError:
        return
    if getattr(fluent, "_agentbench_active_run_normalized", False):
        return
    _orig = fluent.active_run

    def _wrapped():
        r = _orig()
        if isinstance(r, str):
            return types.SimpleNamespace(info=types.SimpleNamespace(run_id=r))
        return r

    fluent.active_run = _wrapped
    mlflow.active_run = _wrapped
    fluent._agentbench_active_run_normalized = True


def _apply_mlflow_genai_evaluate_start_run_patch() -> None:
    """Replace MLflow's ``_start_run_or_reuse_active_run`` for ``genai.evaluate``."""
    _apply_mlflow_active_run_str_normalize()

    def _run_id_from_runish(h: object) -> str:
        if isinstance(h, str):
            return h
        info = getattr(h, "info", None)
        if info is None:
            raise RuntimeError(
                "mlflow.start_run() / active_run() returned a value without .info "
                "(expected ActiveRun or run_id str)."
            )
        return info.run_id

    @contextmanager
    def _fixed():
        from mlflow.tracking import MlflowClient

        active_run = mlflow.active_run()
        if not active_run:
            rh = mlflow.start_run()
            rid = _run_id_from_runish(rh)
            with rh:
                yield _RunIdStr(rid, run=rh)
        else:
            ar = active_run
            if isinstance(ar, str):
                ar = MlflowClient().get_run(ar)
            rid = _run_id_from_runish(ar)
            yield _RunIdStr(rid, run=ar)

    _meb._start_run_or_reuse_active_run = _fixed
    _geb = sys.modules.get("mlflow.genai.evaluation.base")
    if _geb is not None:
        _geb._start_run_or_reuse_active_run = _fixed

    ensure_mlflow_genai_harness_patches()

    try:
        import mlflow.genai.evaluation.context as _gctx
    except ImportError:
        return
    if getattr(_gctx.RealContext, "_agentbench_active_run_str_patch", False):
        return

    def _patched_get_mlflow_run_id(self):
        if self._run_id:
            return self._run_id
        run = mlflow.active_run()
        if not run:
            return None
        if isinstance(run, str):
            return run
        return run.info.run_id

    _gctx.RealContext.get_mlflow_run_id = _patched_get_mlflow_run_id
    _gctx.RealContext._agentbench_active_run_str_patch = True


def ensure_mlflow_genai_harness_patches() -> None:
    """Re-apply harness patches (safe to call before every ``mlflow.genai.evaluate``)."""
    os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
    os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS", "1")
    os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    _apply_exporter_local_cache_patch()
    _apply_get_trace_local_cache_patch()
    _apply_eval_autolog_trace_patch()
    _apply_harness_log_assessments_guard_patch()
    _apply_genai_harness_missing_trace_patch()
    _apply_run_predict_diagnostics()
    _apply_run_score_minimal_trace_fallback()
    _apply_run_single_minimal_trace_fallback()
    _apply_capture_eval_results_patch()
    _apply_batch_link_traces_to_run_patch()


def _apply_eval_autolog_trace_patch() -> None:
    """Disable autolog tracing during eval (prevents duplicate trace exports)."""
    try:
        import mlflow.models.evaluation.utils.trace as _trace_cfg
    except ImportError:
        return
    if getattr(_trace_cfg, "_agentbench_eval_autolog_patch", False):
        return
    _stock = _trace_cfg.configure_autologging_for_evaluation

    @contextmanager
    def _patched(enable_tracing: bool = True):
        if os.environ.get("AGENTBENCH_MLFLOW_EVAL_AUTOLOG_TRACES", "").lower() not in (
            "1", "true", "yes",
        ):
            enable_tracing = False
        with _stock(enable_tracing=enable_tracing):
            yield

    _trace_cfg.configure_autologging_for_evaluation = _patched
    _trace_cfg._agentbench_eval_autolog_patch = True
    _geb = sys.modules.get("mlflow.genai.evaluation.base")
    if _geb is not None:
        _geb.configure_autologging_for_evaluation = _patched


def _apply_harness_log_assessments_guard_patch() -> None:
    """Guard ``_log_assessments`` when trace is None."""
    try:
        import mlflow.genai.evaluation.harness as harness
    except ImportError:
        return
    if getattr(harness, "_agentbench_log_assessments_guard", False):
        return
    if not hasattr(harness, "_agentbench_stock_log_assessments"):
        harness._agentbench_stock_log_assessments = harness._log_assessments
    _stock = harness._agentbench_stock_log_assessments
    _log = logging.getLogger("mlflow.genai.evaluation.harness")

    def _log_assessments(*args, **kwargs):
        trace = kwargs.get("trace")
        if trace is None and len(args) > 1:
            trace = args[1]
        if trace is None:
            return
        if getattr(trace, "info", None) is None:
            return
        tid = trace.info.trace_id
        if tid in _local_eval_trace_cache:
            return
        return _stock(*args, **kwargs)

    harness._log_assessments = _log_assessments
    harness._agentbench_log_assessments_guard = True


def _apply_genai_harness_missing_trace_patch() -> None:
    """``_get_new_expectations`` crashes when ``eval_item.trace`` is None."""
    try:
        import mlflow.genai.evaluation.harness as harness
    except ImportError:
        return
    if not hasattr(harness, "_agentbench_stock_get_new_expectations"):
        harness._agentbench_stock_get_new_expectations = harness._get_new_expectations

    def _patched(eval_item):
        if eval_item.trace is None:
            return [exp for exp in eval_item.get_expectation_assessments()]
        return harness._agentbench_stock_get_new_expectations(eval_item)

    harness._get_new_expectations = _patched
    harness._agentbench_missing_trace_patch = True


def _apply_run_predict_diagnostics() -> None:
    """Wrap ``_run_predict`` to log what predict_fn actually returns and what the trace looks like."""
    try:
        import mlflow.genai.evaluation.harness as harness
    except ImportError:
        return
    if getattr(harness, "_run_predict", None) is None:
        return
    if getattr(harness, "_agentbench_run_predict_diag", False):
        return
    _orig_predict = harness._run_predict

    def _run_predict_diag(*args, **kwargs):
        # Print _run_predict source once (40 lines to see predict_fn call)
        if not getattr(harness, "_agentbench_printed_predict_sig", False):
            import inspect
            try:
                src_lines = inspect.getsource(_orig_predict).split("\n")[:40]
                for ln in src_lines:
                    print(f"[agentbench] _run_predict src: {ln}")
            except Exception as e:
                print(f"[agentbench] _run_predict source error: {e}")
            harness._agentbench_printed_predict_sig = True

        result = _orig_predict(*args, **kwargs)

        # args[0] is eval_item per the signature
        eval_item = args[0] if args else None
        if eval_item is not None and hasattr(eval_item, "outputs"):
            print(f"[agentbench] _run_predict done: outputs={repr(eval_item.outputs)[:200]}, "
                  f"error_message={repr(eval_item.error_message)[:300]}, "
                  f"trace={'yes' if eval_item.trace else 'no'}")
        return result

    harness._run_predict = _run_predict_diag
    harness._agentbench_run_predict_diag = True
    print("[agentbench] _run_predict diagnostic patch applied")


def _apply_run_score_minimal_trace_fallback() -> None:
    """MLflow 3.10+ ``_run_score`` runs after predict; ``trace`` may still be None."""
    try:
        import mlflow.genai.evaluation.harness as harness
    except ImportError:
        return
    if getattr(harness, "_run_score", None) is None:
        return
    if not hasattr(harness, "_agentbench_stock_run_score"):
        harness._agentbench_stock_run_score = harness._run_score

    def _run_score(*args, **kwargs):
        eval_item = kwargs.get("eval_item") if "eval_item" in kwargs else (args[0] if args else None)
        if eval_item is not None and eval_item.trace is None:
            eval_item.trace = _build_trace_with_retrieval(eval_item)
        result = harness._agentbench_stock_run_score(*args, **kwargs)
        if result is not None:
            assessments = getattr(result, "assessments", [])
            for a in assessments:
                err = getattr(a, "error", None)
                if err is not None:
                    print(f"[agentbench] SCORER ERROR {getattr(a, 'name', '?')}: "
                          f"{getattr(err, 'error_message', repr(err))}")
        return result

    harness._run_score = _run_score
    harness._agentbench_run_score_minimal_trace_patch = True


def _apply_run_single_minimal_trace_fallback() -> None:
    """After ``predict_fn`` runs, ``get_trace`` may return None for serving endpoints.

    With the exporter cache patch, ``get_trace`` should now succeed.  But if it
    still returns None (e.g. predict_fn doesn't create any spans), fall back to
    building a minimal trace from the outputs.
    """
    try:
        from mlflow.genai.evaluation import context
        from mlflow.genai.evaluation.entities import EvalResult
        from mlflow.genai.evaluation.utils import is_none_or_nan, validate_tags
        from mlflow.genai.evaluation import harness
        from mlflow.pyfunc.context import Context, set_prediction_context
        from mlflow.utils.mlflow_tags import IMMUTABLE_TAGS
    except ImportError as exc:
        print(f"[agentbench] _run_single patch: import failed ({exc})")
        return
    # Discover harness API for diagnostics (MLflow 3.11+ renamed _run_single)
    harness_funcs = [x for x in dir(harness) if callable(getattr(harness, x, None)) and not x.startswith("__")]
    print(f"[agentbench] harness API: {harness_funcs}")
    if not hasattr(harness, "_run_single"):
        print("[agentbench] _run_single patch: harness has no _run_single — predict_fn returns str, so stock harness should work")
        return
    if not hasattr(harness, "_agentbench_stock_run_single"):
        harness._agentbench_stock_run_single = harness._run_single

    _orig = harness._agentbench_stock_run_single
    _hlog = logging.getLogger("mlflow.genai.evaluation.harness")

    def _run_single(eval_item, scorers, run_id=None, predict_fn=None):
        print(f"[agentbench] _run_single CALLED: predict_fn={predict_fn is not None}, "
              f"inputs={list(eval_item.inputs.keys()) if isinstance(eval_item.inputs, dict) else type(eval_item.inputs).__name__}")
        if run_id:
            ctx = context.get_context()
            ctx.set_mlflow_run_id(run_id)

        if not predict_fn:
            return _orig(eval_item, scorers, run_id, predict_fn)

        eval_request_id = str(uuid.uuid4())
        with set_prediction_context(Context(request_id=eval_request_id, is_evaluate=True)):
            try:
                eval_item.outputs = predict_fn(eval_item.inputs)
            except Exception as e:
                eval_item.error_message = (
                    f"Failed to invoke the predict_fn with {eval_item.inputs}: {e}"
                )

        # Normalize outputs: scorers need a plain answer string, not {"answer":..,"retrieved_context":..}
        _raw_outputs = eval_item.outputs
        _chunks = _extract_retrieval_chunks_from_outputs(_raw_outputs)
        if isinstance(_raw_outputs, dict) and "answer" in _raw_outputs:
            eval_item.outputs = str(_raw_outputs["answer"])
            print(f"[agentbench] outputs normalized: dict->str ({len(eval_item.outputs)} chars)")

        eval_item.trace = mlflow.get_trace(eval_request_id, silent=True)

        if eval_item.trace is None:
            eval_item.trace = _build_trace_with_retrieval(eval_item, _chunks)
        else:
            if _chunks and not _trace_has_retriever_span(eval_item.trace):
                eval_item.trace = _build_trace_with_retrieval(eval_item, _chunks)

        assessments = harness._compute_eval_scores(eval_item=eval_item, scorers=scorers)
        for a in assessments:
            err = getattr(a, "error", None)
            if err is not None:
                print(f"[agentbench] SCORER ERROR {getattr(a, 'name', '?')}: "
                      f"{getattr(err, 'error_message', err)}")
        assessments.extend(harness._get_new_expectations(eval_item))
        eval_result = EvalResult(eval_item=eval_item, assessments=assessments)

        tags = eval_item.tags if not is_none_or_nan(eval_item.tags) else {}
        validate_tags(tags)

        if eval_item.trace is None:
            return eval_result

        tid = eval_item.trace.info.trace_id
        is_local = tid in _local_eval_trace_cache

        if not is_local:
            for key in tags.keys() - IMMUTABLE_TAGS:
                try:
                    mlflow.set_trace_tag(trace_id=tid, key=key, value=tags[key])
                except Exception:
                    pass
            try:
                harness._log_assessments(
                    run_id=run_id,
                    trace=eval_item.trace,
                    assessments=eval_result.assessments,
                )
            except Exception:
                pass

        return eval_result

    harness._run_single = _run_single
    harness._agentbench_run_single_minimal_trace_patch = True
    print("[agentbench] _run_single patch applied")


_last_eval_results: list = []


def get_last_eval_results() -> list:
    """Return the per-item EvalResult objects captured from the last evaluate() call."""
    return list(_last_eval_results)


def _apply_capture_eval_results_patch() -> None:
    """Capture per-item EvalResult objects from harness.run for downstream extraction."""
    try:
        import mlflow.genai.evaluation.harness as harness
    except ImportError:
        return
    if getattr(harness, "_agentbench_capture_eval_results_patch", False):
        return
    if not hasattr(harness, "_agentbench_stock_harness_run"):
        harness._agentbench_stock_harness_run = harness.run

    _stock = harness._agentbench_stock_harness_run

    def _patched_run(**kwargs):
        global _last_eval_results
        _last_eval_results.clear()
        result = _stock(**kwargs)
        # After run completes, harness._last_eval_results_for_capture should have data
        # But we can't access eval_results from here directly since run() doesn't expose them.
        # Instead, we patch compute_aggregated_metrics to capture eval_results.
        return result

    # Actually, a simpler approach: patch compute_aggregated_metrics which receives eval_results
    if not hasattr(harness, "_agentbench_stock_compute_aggregated_metrics"):
        harness._agentbench_stock_compute_aggregated_metrics = harness.compute_aggregated_metrics

    _stock_cam = harness._agentbench_stock_compute_aggregated_metrics

    def _cam_with_capture(eval_results, **kwargs):
        global _last_eval_results
        _last_eval_results = list(eval_results) if eval_results else []
        print(f"[agentbench] captured {len(_last_eval_results)} eval_results for per-question extraction")
        return _stock_cam(eval_results, **kwargs)

    harness.compute_aggregated_metrics = _cam_with_capture
    harness._agentbench_capture_eval_results_patch = True
    print("[agentbench] capture eval_results patch applied (via compute_aggregated_metrics)")


def _apply_batch_link_traces_to_run_patch() -> None:
    """``batch_link_traces_to_run`` crashes if any ``eval_item.trace`` is None."""
    try:
        import mlflow.genai.utils.trace_utils as tu
    except ImportError:
        return
    if not hasattr(tu, "_agentbench_stock_batch_link_traces_to_run"):
        tu._agentbench_stock_batch_link_traces_to_run = tu.batch_link_traces_to_run

    def batch_link_traces_to_run(*args, **kwargs):
        from mlflow.tracking.client import MlflowClient

        if len(args) >= 2:
            run_id, eval_results = args[0], args[1]
            max_batch_size = args[2] if len(args) > 2 else kwargs.get("max_batch_size", 100)
        else:
            run_id = kwargs.get("run_id")
            eval_results = kwargs.get("eval_results", [])
            max_batch_size = kwargs.get("max_batch_size", 100)

        for er in eval_results or []:
            if er is not None and er.eval_item.trace is None:
                er.eval_item.trace = _build_trace_with_retrieval(er.eval_item)

        # Only link traces that exist on the backend (not local-only cache).
        trace_ids = [
            er.eval_item.trace.info.trace_id
            for er in (eval_results or [])
            if er is not None
            and er.eval_item.trace is not None
            and er.eval_item.trace.info.trace_id not in _local_eval_trace_cache
        ]
        if not trace_ids:
            return

        for i in range(0, len(trace_ids), max_batch_size):
            batch = trace_ids[i : i + max_batch_size]
            try:
                MlflowClient().link_traces_to_run(run_id=run_id, trace_ids=batch)
            except Exception as e:
                if "Linking traces to runs is not supported in FileStore." in str(e):
                    return
                _logger.warning("Failed to link batch of traces to run: %s", e)

    tu.batch_link_traces_to_run = batch_link_traces_to_run
    tu._agentbench_batch_link_patch = True
    try:
        import mlflow.genai.evaluation.harness as harness_mod
    except ImportError:
        return
    harness_mod.batch_link_traces_to_run = batch_link_traces_to_run


# ---------------------------------------------------------------------------
# Apply patches at import time
# ---------------------------------------------------------------------------

_apply_mlflow_genai_evaluate_start_run_patch()

# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------

from mlflow.genai.scorers import (
    Correctness,
    RelevanceToQuery,
    RetrievalGroundedness,
    RetrievalRelevance,
    ToolCallCorrectness,
    ToolCallEfficiency,
    Safety,
)
try:
    from mlflow.genai.scorers import scorer as _scorer_decorator
except ImportError:
    _scorer_decorator = None
    print("[agentbench] WARNING: mlflow.genai.scorers.scorer not available; factual_accuracy scorer disabled")
from mlflow.genai.judges import make_judge

_DEFAULT_JUDGE = "databricks-claude-sonnet-4-6"


def judge_model_uri() -> str:
    ep = os.environ.get("AGENTBENCH_JUDGE_ENDPOINT", _DEFAULT_JUDGE).strip()
    return f"endpoints:/{ep}"


def _judge_model_for_make_judge() -> str:
    """Model URI for ``mlflow.genai.judges.make_judge`` (requires ``provider:/model`` format)."""
    ep = os.environ.get("AGENTBENCH_JUDGE_ENDPOINT", _DEFAULT_JUDGE).strip()
    return f"databricks:/{ep}"


_judge_model = _judge_model_for_make_judge()

_CLINICAL_RUBRIC = """Score 1-5:
1: Uses wrong clinical terms or misinterprets statistics (e.g., confuses OS with PFS, wrong units)
2: Mostly correct terms but imprecise or misleading quantification (e.g., 'many patients' without context)
3: Correct terminology, minor statistical imprecision (e.g., rounds correctly but omits CI)
4: Accurate terminology and statistics, minor omissions (e.g., correct rate but missing denominator context)
5: Expert-level clinical precision with correct CIs, rates, terminology, and appropriate caveats"""

_SQL_RUBRIC = """Score 1-5:
1: SQL is syntactically invalid or queries wrong tables entirely
2: SQL targets correct tables but has wrong join conditions, filters, or aggregation
3: SQL is structurally correct but returns a superset/subset of the expected results (off-by-one filter, missing GROUP BY)
4: SQL returns correct results but is suboptimal (unnecessary subqueries, missing indexes hints) or formatting differs
5: SQL is correct, efficient, and produces results matching the gold query exactly"""

_CITATION_RUBRIC = """Score 1-5:
1: Citations are fabricated or reference non-existent sources
2: Citations exist but do not support the claims they are attached to
3: Most citations are accurate but some are loosely connected or paraphrased beyond recognition
4: Citations accurately reflect source content with minor paraphrasing that preserves meaning
5: All citations are precise, traceable to specific source spans, and faithfully represent the original text"""


def _instructions_judge(name: str, description: str, rubric: str) -> object:
    return make_judge(
        name=name,
        description=description,
        instructions=(
            f"{description}\n\n"
            "User question / inputs: {{ inputs }}\n"
            "Model answer to score: {{ outputs }}\n"
            "Reference expectations (gold guidance): {{ expectations }}\n\n"
            f"{rubric}\n\n"
            "Return a single integer score in the 1-5 range per the rubric."
        ),
        model=_judge_model,
        feedback_value_type=int,
    )


clinical_precision = _instructions_judge(
    "clinical_precision",
    "Does the response use clinically accurate terminology and correct statistical interpretations?",
    _CLINICAL_RUBRIC,
)

sql_correctness = _instructions_judge(
    "sql_correctness",
    "Does the agent's SQL query or tabular result match the gold result set or numeric aggregates?",
    _SQL_RUBRIC,
)

citation_accuracy = _instructions_judge(
    "citation_accuracy",
    "Do citations in the answer correspond to actual spans in retrieved documents or query results?",
    _CITATION_RUBRIC,
)

def _execute_ground_truth_sql(sql: str) -> str:
    """Execute ground_truth_sql via the Statement API and return a formatted result."""
    import time as _time
    from databricks.sdk import WorkspaceClient

    wid = os.environ.get("SQL_WAREHOUSE_ID") or os.environ.get("DATABRICKS_SQL_WAREHOUSE_ID", "")
    if not wid:
        return "(no SQL warehouse for ground truth execution)"
    w = WorkspaceClient()
    resp = w.statement_execution.execute_statement(warehouse_id=wid, statement=sql, wait_timeout="0s")
    stmt_id = resp.statement_id
    deadline = _time.time() + 60
    while _time.time() < deadline:
        status = w.statement_execution.get_statement(stmt_id)
        state = str(getattr(status.status, "state", "")).upper()
        if "SUCCEEDED" in state:
            cols = [c.name for c in (status.manifest.schema.columns or [])]
            rows = status.result.data_array or []
            if not rows:
                return "(no rows)"
            header = " | ".join(cols)
            body = "\n".join(" | ".join(str(v) for v in r) for r in rows[:20])
            return f"{header}\n{body}"
        if "FAILED" in state or "CANCELED" in state:
            return f"(SQL failed: {getattr(status.status, 'error', 'unknown')})"
        _time.sleep(2)
    return "(SQL timed out)"


def _factual_accuracy_fn(inputs, outputs, expectations):
    """Execute ground_truth_sql, compare the actual result to the model answer."""
    try:
        print(f"[agentbench] factual_accuracy called: expectations keys={list((expectations or {}).keys())}, "
              f"has ground_truth_sql={bool((expectations or {}).get('ground_truth_sql'))}")
        gold_sql = (expectations or {}).get("ground_truth_sql")
        if not gold_sql:
            print(f"[agentbench] factual_accuracy: no ground_truth_sql, returning None. expectations={expectations}")
            return None

        print(f"[agentbench] factual_accuracy: executing SQL: {gold_sql[:100]}...")
        actual = _execute_ground_truth_sql(gold_sql)
        print(f"[agentbench] factual_accuracy: SQL result: {actual[:200]}")
        if actual.startswith("("):
            print(f"[agentbench] factual_accuracy: SQL issue: {actual}")
            return None

        answer = outputs if isinstance(outputs, str) else str(outputs)
        question = (inputs or {}).get("question", "")

        from databricks_langchain import ChatDatabricks
        judge_ep = os.environ.get("AGENTBENCH_JUDGE_ENDPOINT", _DEFAULT_JUDGE)
        judge = ChatDatabricks(endpoint=judge_ep, temperature=0, max_tokens=256)
        prompt = (
            "You are a data accuracy judge. Compare the MODEL ANSWER to the ACTUAL SQL RESULT.\n\n"
            f"QUESTION: {question}\n\n"
            f"ACTUAL SQL RESULT (ground truth):\n{actual}\n\n"
            f"MODEL ANSWER:\n{answer}\n\n"
            "Does the model answer contain the correct numeric value or factual content "
            "from the SQL result? Minor formatting differences are OK.\n"
            "Reply ONLY 'yes' or 'no'."
        )
        resp = judge.invoke(prompt)
        verdict = (resp.content or "").strip().lower()
        score = 1.0 if verdict.startswith("yes") else 0.0
        print(f"[agentbench] factual_accuracy: verdict={verdict}, score={score}")
        return score
    except Exception as e:
        print(f"[agentbench] factual_accuracy scorer error: {e}")
        return None


_factual_accuracy_fn.__name__ = "factual_accuracy"

factual_accuracy = None
if _scorer_decorator is not None:
    try:
        factual_accuracy = _scorer_decorator(_factual_accuracy_fn)
        print("[agentbench] factual_accuracy scorer created successfully")
    except Exception as _fa_err:
        print(f"[agentbench] factual_accuracy scorer creation failed: {_fa_err}")
else:
    print("[agentbench] factual_accuracy scorer not created (@scorer decorator unavailable)")


CORE_SCORERS = [Correctness(), RelevanceToQuery()]
RETRIEVAL_SCORERS = [RetrievalGroundedness(), RetrievalRelevance()]
TOOL_SCORERS = [ToolCallCorrectness(), ToolCallEfficiency()]
SQL_SCORERS = [sql_correctness]
DOMAIN_SCORERS = [clinical_precision, citation_accuracy]
APPROACH_SCORER_MAP = {
    "R01": CORE_SCORERS,
    "R02": CORE_SCORERS + DOMAIN_SCORERS,
    "R03": CORE_SCORERS + SQL_SCORERS,
    "R04": CORE_SCORERS + SQL_SCORERS,
    "R05": CORE_SCORERS,
    "R06": CORE_SCORERS,
    "R07": CORE_SCORERS + SQL_SCORERS,
    "R08": CORE_SCORERS,
    "R09": CORE_SCORERS + SQL_SCORERS,
    "A01": CORE_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A02": CORE_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A03": CORE_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A04": CORE_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A05": CORE_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A06": CORE_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A07": CORE_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
}


def get_scorers(approach_id: str) -> list:
    """Return the scorer subset appropriate for a given approach short_id (R01, A02, ...)."""
    return APPROACH_SCORER_MAP.get(approach_id, CORE_SCORERS)


def scorer_names_for_approach(approach_id: str) -> list[str]:
    """Human-readable scorer names for logging and manifests."""
    return [_scorer_name(s) for s in get_scorers(approach_id)]


def _scorer_name(s) -> str:
    return getattr(s, "name", type(s).__name__)
