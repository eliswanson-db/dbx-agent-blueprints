"""Shared test fixtures for AgentBench.

The default ``mlflow`` stub exists because importing real ``mlflow`` pulls ``mlflow.genai`` and is
slow; it also means unit tests do **not** validate Databricks import-order / ``active_run()`` quirks.
For a real check, run ``python scripts/verify_mlflow_genai_patch.py`` on a cluster (see script).
"""
import os
import sys
import types
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest


def _install_mlflow_stub():
    """Minimal mlflow + genai.scorers + genai.judges + metrics so backend.scorers.registry imports."""
    if os.environ.get("AGENTBENCH_USE_MLFLOW_STUB", "1") == "0":
        return
    if "mlflow" in sys.modules and getattr(sys.modules["mlflow"], "_agentbench_stub", False):
        return
    m = types.ModuleType("mlflow")
    m._agentbench_stub = True
    m.get_trace = MagicMock()
    m.get_experiment_by_name = MagicMock()
    m.search_traces = MagicMock()
    m.MlflowClient = MagicMock()
    m.set_experiment = MagicMock()
    m.log_param = MagicMock()

    class _StubRun:
        info = types.SimpleNamespace(run_id="stub-run-id")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

    m.start_run = MagicMock(return_value=_StubRun())
    m.active_run = MagicMock(return_value=None)
    sys.modules["mlflow"] = m

    models_pkg = types.ModuleType("mlflow.models")
    eval_pkg = types.ModuleType("mlflow.models.evaluation")
    meb = types.ModuleType("mlflow.models.evaluation.base")

    @contextmanager
    def _placeholder_start_run():
        yield "stub-run-id"

    meb._start_run_or_reuse_active_run = _placeholder_start_run
    sys.modules["mlflow.models"] = models_pkg
    sys.modules["mlflow.models.evaluation"] = eval_pkg
    sys.modules["mlflow.models.evaluation.base"] = meb
    genai_mod = types.ModuleType("mlflow.genai")
    genai_mod.evaluate = MagicMock()
    sys.modules["mlflow.genai"] = genai_mod
    m.genai = genai_mod
    scorers = types.ModuleType("mlflow.genai.scorers")
    for name in (
        "Correctness",
        "RelevanceToQuery",
        "RetrievalGroundedness",
        "RetrievalRelevance",
        "ToolCallCorrectness",
        "ToolCallEfficiency",
        "Safety",
    ):
        setattr(scorers, name, type(name, (), {}))
    sys.modules["mlflow.genai.scorers"] = scorers
    judges_mod = types.ModuleType("mlflow.genai.judges")

    def make_judge(**kwargs):
        mock = MagicMock()
        mock.name = kwargs.get("name", "unknown")
        return mock

    judges_mod.make_judge = make_judge
    sys.modules["mlflow.genai.judges"] = judges_mod
    metrics = types.ModuleType("mlflow.metrics")

    def make_genai_metric(**kwargs):
        mock = MagicMock()
        mock.name = kwargs.get("name", "unknown")
        return mock

    metrics.make_genai_metric = make_genai_metric
    sys.modules["mlflow.metrics"] = metrics


_install_mlflow_stub()

# Stub heavy Databricks/Spark imports for unit tests
STUB_MODULES = [
    "pyspark",
    "pyspark.sql",
    "pyspark.sql.functions",
    "pyspark.sql.types",
    "databricks.sdk",
    "databricks.sdk.service.sql",
    "databricks.sdk.service.serving",
    "databricks.vector_search",
    "databricks.vector_search.client",
    "mlflow.data",
    "dbldatagen",
]

for mod in STUB_MODULES:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()


# ---------------------------------------------------------------------------
# Common fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_chat_request():
    return {"question": "How many Phase III NSCLC trials are recruiting?", "approach": "R03_genie_tool"}


@pytest.fixture
def sample_eval_question():
    return {
        "question_id": "L1_001",
        "question": "How many Phase III NSCLC trials are currently recruiting?",
        "tier": "L1",
        "expected_facts": ["count of trials", "Phase III", "NSCLC", "Recruiting"],
        "ground_truth_sql": "SELECT COUNT(*) FROM agentbench.clinical_trials.trials WHERE phase = 'Phase III' AND indication = 'NSCLC' AND status = 'Recruiting'",
        "source_tables": ["trials"],
        "difficulty_notes": "Single table lookup with two filter conditions",
    }


# ---------------------------------------------------------------------------
# Phase 1: eval dataset fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def eval_questions_by_tier():
    """Representative questions from each tier for spot-check tests."""
    return {
        "L1": [
            {"question_id": "L1_001", "question": "How many Phase III NSCLC trials are recruiting?", "tier": "L1"},
            {"question_id": "L1_010", "question": "What is the enrollment target for trial NCT00000042?", "tier": "L1"},
            {"question_id": "L1_020", "question": "How many patients are enrolled in Phase II AML trials?", "tier": "L1"},
        ],
        "L2": [
            {"question_id": "L2_001", "question": "What is the median Grade 3+ AE rate in completed Phase III trials?", "tier": "L2"},
            {"question_id": "L2_010", "question": "Compare median OS across treatment arms for NSCLC trials", "tier": "L2"},
            {"question_id": "L2_020", "question": "Which indications have the highest discontinuation rate due to AEs?", "tier": "L2"},
        ],
        "L3": [
            {"question_id": "L3_001", "question": "What dose modification guidance exists for Grade 2 peripheral neuropathy?", "tier": "L3"},
            {"question_id": "L3_010", "question": "What eligibility criteria changes were made in melanoma trial amendments?", "tier": "L3"},
        ],
        "L4": [
            {"question_id": "L4_001", "question": "For trials with >15% screen failure in EU, what amendments changed eligibility?", "tier": "L4"},
            {"question_id": "L4_010", "question": "For NSCLC trials requiring prior platinum with ECOG<=1, what was the hematologic AE rate and what do amendments say about dose modifications?", "tier": "L4"},
        ],
    }


@pytest.fixture
def retrieval_approach_ids():
    """All 9 retrieval approach IDs."""
    return [
        "R01_prompt_stuffing",
        "R02_simple_rag",
        "R03_genie_tool",
        "R04_genie_plus_rag",
        "R05_parallel_vs_sequential",
        "R06_uc_functions_rag",
        "R07_custom_sql_writer",
        "R08_planning_vs_retrieval",
        "R09_enriched_genie",
    ]
