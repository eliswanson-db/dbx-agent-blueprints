#!/usr/bin/env python3
"""Preflight for E-02 on Databricks: verify registry patches real MLflow (not covered by pytest).

``tests/conftest.py`` installs a stub ``mlflow`` module before importing ``backend.scorers.registry``.
That keeps CI fast but cannot catch bugs that only appear with the real ``mlflow.genai`` import graph.

Run from repo root on a cluster (or locally with ``uv run python scripts/verify_mlflow_genai_patch.py``):

    cd /path/to/parallel_workers && uv run python scripts/verify_mlflow_genai_patch.py

Exit 0 if patches are active; nonzero with a clear message otherwise.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

    os.environ.setdefault("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")

    # Import registry first — same order as E02 after widgets (loads real mlflow + patches geb).
    import backend.scorers.registry  # noqa: F401

    import mlflow.genai.evaluation.base as geb
    import mlflow.genai.evaluation.context as gctx
    import mlflow.tracking.fluent as fluent

    if not getattr(fluent, "_agentbench_active_run_normalized", False):
        print(
            "FAIL: mlflow.tracking.fluent.active_run was not wrapped (str run id normalize).",
            file=sys.stderr,
        )
        return 1

    fn = geb._start_run_or_reuse_active_run
    if getattr(fn, "__name__", None) != "_fixed":
        print(
            "FAIL: mlflow.genai.evaluation.base._start_run_or_reuse_active_run is not the "
            "registry _fixed() patch. Import order may differ from E02, or MLflow layout changed.",
            file=sys.stderr,
        )
        return 1

    if not getattr(gctx.RealContext, "_agentbench_active_run_str_patch", False):
        print(
            "FAIL: RealContext.get_mlflow_run_id was not patched for str active_run().",
            file=sys.stderr,
        )
        return 1

    import mlflow.genai.evaluation.harness as harness
    import mlflow.genai.utils.trace_utils as tu

    if not getattr(harness, "_agentbench_missing_trace_patch", False):
        print(
            "FAIL: harness._get_new_expectations missing-trace patch not applied "
            "(MLflow 3.10+ _run_score path needs this).",
            file=sys.stderr,
        )
        return 1
    if getattr(harness, "_run_score", None) is not None and not getattr(
        harness, "_agentbench_run_score_minimal_trace_patch", False
    ):
        print(
            "FAIL: harness._run_score minimal-trace wrapper not applied.",
            file=sys.stderr,
        )
        return 1

    if not getattr(tu, "_agentbench_batch_link_patch", False):
        print(
            "FAIL: trace_utils.batch_link_traces_to_run was not patched (None traces at link step).",
            file=sys.stderr,
        )
        return 1

    if harness.batch_link_traces_to_run is not tu.batch_link_traces_to_run:
        print(
            "FAIL: harness.batch_link_traces_to_run is still the stale import from trace_utils; "
            "registry must assign harness_mod.batch_link_traces_to_run = patched.",
            file=sys.stderr,
        )
        return 1

    print(
        "OK: MLflow genai evaluate patches (geb _fixed, RealContext, harness + trace_utils)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
