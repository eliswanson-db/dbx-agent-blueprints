"""Scorer registry parity with E-01."""
from backend.scorers.registry import get_scorers, scorer_names_for_approach, judge_model_uri


def test_get_scorers_r02_includes_retrieval():
    s = get_scorers("R02")
    names = [type(x).__name__ for x in s]
    assert "RetrievalGroundedness" in names
    assert "Correctness" in names


def test_get_scorers_r03_sql_not_retrieval_only():
    s = get_scorers("R03")
    names = scorer_names_for_approach("R03")
    assert "sql_correctness" in names
    assert "RetrievalGroundedness" not in [type(x).__name__ for x in s]


def test_judge_model_uri_format():
    assert judge_model_uri().startswith("endpoints:/")


def test_a02_scorers():
    s = get_scorers("A02")
    assert len(s) >= 5
