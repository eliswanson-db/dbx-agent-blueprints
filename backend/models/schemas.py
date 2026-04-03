from pydantic import BaseModel
from typing import Optional


class ChatRequest(BaseModel):
    question: str
    approach: str
    context_hint: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    trace_id: Optional[str] = None
    approach: str
    latency_ms: Optional[float] = None


class BenchmarkRequest(BaseModel):
    approaches: list[str]
    dataset_version: str = "v1"
    tiers: Optional[list[str]] = None
    max_questions: Optional[int] = None


class BenchmarkJobStatus(BaseModel):
    job_id: str
    status: str
    progress: Optional[float] = None


class BenchmarkResult(BaseModel):
    approach: str
    tier: str
    scorer: str
    score: float
    run_id: str


class EvalQuestion(BaseModel):
    question_id: str
    question: str
    tier: str
    expected_facts: list[str]
    ground_truth_sql: Optional[str] = None
    source_tables: list[str]
    difficulty_notes: str


class TraceDetail(BaseModel):
    trace_id: str
    approach: Optional[str] = None
    question: Optional[str] = None
    status: Optional[str] = None
