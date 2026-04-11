"""Single source of truth for mlflow.genai.evaluate scorers (mirrors notebooks/evals/E01_scorer_definitions)."""

from __future__ import annotations

import os

# Before importing mlflow.genai: genai.evaluate's trace validation can wrap predict_fn and raise
# RuntimeError: generator didn't stop after throw() against Databricks serving endpoints.
os.environ["MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION"] = "true"

from mlflow.genai.scorers import (
    Correctness,
    RelevanceToQuery,
    RetrievalGroundedness,
    RetrievalRelevance,
    ToolCallCorrectness,
    ToolCallEfficiency,
    Safety,
)

from mlflow.genai.judges import make_judge

_DEFAULT_JUDGE = "databricks-meta-llama-3-3-70b-instruct"


def judge_model_uri() -> str:
    ep = os.environ.get("AGENTBENCH_JUDGE_ENDPOINT", _DEFAULT_JUDGE).strip()
    return f"endpoints:/{ep}"


_judge_model = judge_model_uri()

# ``mlflow.genai.evaluate`` (MLflow 3.10+) requires ``mlflow.genai.scorers.base.Scorer`` instances.
# Legacy ``make_genai_metric`` returns ``CallableEvaluationMetric``, which is not accepted.
# Custom LLM judges must use ``make_judge`` (returns ``InstructionsJudge`` ⊂ ``Scorer``).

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

CORE_SCORERS = [Correctness(), RelevanceToQuery(), Safety()]
RETRIEVAL_SCORERS = [RetrievalGroundedness(), RetrievalRelevance()]
TOOL_SCORERS = [ToolCallCorrectness(), ToolCallEfficiency()]
SQL_SCORERS = [sql_correctness]
DOMAIN_SCORERS = [clinical_precision, citation_accuracy]

APPROACH_SCORER_MAP = {
    "R01": CORE_SCORERS,
    "R02": CORE_SCORERS + RETRIEVAL_SCORERS + DOMAIN_SCORERS,
    "R03": CORE_SCORERS + SQL_SCORERS,
    "R04": CORE_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS,
    "R05": CORE_SCORERS + RETRIEVAL_SCORERS,
    "R06": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS,
    "R07": CORE_SCORERS + SQL_SCORERS,
    "R08": CORE_SCORERS + RETRIEVAL_SCORERS,
    "R09": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS,
    "A01": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A02": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A03": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A04": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A05": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A06": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A07": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
}


def get_scorers(approach_id: str) -> list:
    """Return the scorer subset appropriate for a given approach short_id (R01, A02, ...)."""
    return APPROACH_SCORER_MAP.get(approach_id, CORE_SCORERS)


def scorer_names_for_approach(approach_id: str) -> list[str]:
    """Human-readable scorer names for logging and manifests."""
    return [_scorer_name(s) for s in get_scorers(approach_id)]


def _scorer_name(s) -> str:
    return getattr(s, "name", type(s).__name__)
