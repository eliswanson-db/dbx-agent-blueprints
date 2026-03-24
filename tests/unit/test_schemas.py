"""Tests for Pydantic schemas."""
from backend.models.schemas import ChatRequest, ChatResponse, BenchmarkRequest, EvalQuestion


def test_chat_request_minimal():
    req = ChatRequest(question="test?", approach="R01_prompt_stuffing")
    assert req.context_hint is None


def test_chat_response():
    resp = ChatResponse(answer="42", approach="R01_prompt_stuffing")
    assert resp.trace_id is None
    assert resp.latency_ms is None


def test_benchmark_request_defaults():
    req = BenchmarkRequest(approaches=["R01_prompt_stuffing"])
    assert req.dataset_version == "v1"
    assert req.tiers is None
