"""Scorer registry parity with E-01."""
from backend.scorers.registry import (
    get_scorers,
    scorer_names_for_approach,
    judge_model_uri,
    _extract_retrieval_chunks_from_outputs,
    _local_eval_trace_cache,
)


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


def test_extract_retrieval_chunks_from_outputs():
    assert _extract_retrieval_chunks_from_outputs(None) == []
    assert _extract_retrieval_chunks_from_outputs({}) == []
    assert _extract_retrieval_chunks_from_outputs({"retrieved_context": ["a", "b"]}) == [
        {"page_content": "a", "metadata": {}},
        {"page_content": "b", "metadata": {}},
    ]
    assert _extract_retrieval_chunks_from_outputs(
        {"retrieved_context": [{"page_content": "x", "metadata": {"doc_uri": "u"}}]}
    ) == [{"page_content": "x", "metadata": {"doc_uri": "u"}}]


def test_local_eval_trace_cache_is_dict():
    assert isinstance(_local_eval_trace_cache, dict)
