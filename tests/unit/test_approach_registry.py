"""Tests for the approach registry."""
from backend.services.approach_registry import list_approaches, get_approach, get_endpoint_name


def test_list_all_approaches():
    approaches = list_approaches()
    assert len(approaches) == 16


def test_list_retrieval_approaches():
    approaches = list_approaches(category="retrieval")
    assert len(approaches) == 9
    assert all(a.category == "retrieval" for a in approaches)


def test_list_agent_approaches():
    approaches = list_approaches(category="agent")
    assert len(approaches) == 7


def test_get_known_approach():
    approach = get_approach("R01_prompt_stuffing")
    assert approach is not None
    assert approach.name == "R-01: Prompt Stuffing"


def test_get_unknown_approach():
    assert get_approach("nonexistent") is None


def test_get_endpoint_name():
    name = get_endpoint_name("A02_langgraph_agent")
    assert name == "agentbench-a02-langgraph-agent"
