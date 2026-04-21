"""A-02: LangGraph Multi-Step Agent -- Graph-based orchestration with explicit state.

Nodes: teaching_guidance_skill (deterministic domain hints), query_parser, sql_executor,
rag_retriever, synthesizer, validator.
Edges: conditional routing based on question type classification.
"""
import os
import re
from typing import Literal, Optional, TypedDict

from databricks_langchain import ChatDatabricks
from databricks.vector_search.client import VectorSearchClient
from langgraph.graph import END, StateGraph

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-6")
CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
VS_INDEX = f"{CATALOG}.{SCHEMA}.vs_protocols_dense"

_base_llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
_token_accumulator = [0]


class _TokenTrackingLLM:
    """Wraps ChatDatabricks to accumulate token usage across calls."""
    def __init__(self, base):
        self._base = base

    def invoke(self, *args, **kwargs):
        resp = self._base.invoke(*args, **kwargs)
        meta = getattr(resp, "response_metadata", {}) or {}
        usage = meta.get("token_usage") or meta.get("usage") or {}
        _token_accumulator[0] += int(usage.get("total_tokens") or usage.get("total_token_count") or 0)
        return resp

    def __getattr__(self, name):
        return getattr(self._base, name)


llm = _TokenTrackingLLM(_base_llm)


def teaching_guidance_skill(question: str) -> str:
    """Retrieve relevant table/column metadata from vector index for domain guidance."""
    from agents.shared import query_table_metadata

    metadata = query_table_metadata(question, k=4)
    if metadata:
        return f"Data dictionary context:\n{metadata}"
    q = question.lower()
    hints: list[str] = []
    if re.search(r"\badverse|ae\b|safety", q):
        hints.append("Adverse events: `adverse_events` joined to `trials`/`patients` on trial and subject keys.")
    if re.search(r"\blab\b|creatinine|glucose|cbc", q):
        hints.append("Labs: `lab_results` with measure/time filters.")
    if re.search(r"\bpatient|enrollment|cohort|demographic", q):
        hints.append("Patients: `patients` links to `trials`.")
    if re.search(r"\bprotocol|amendment|inclusion|exclusion", q):
        hints.append("Narrative: vector index `vs_protocols_dense` and `protocol_amendments`.")
    if re.search(r"\bsite|country|region", q):
        hints.append("Site metrics: `site_performance` for operational KPIs.")
    if not hints:
        hints.append("Tables: trials, patients, adverse_events, lab_results, site_performance, protocol_amendments.")
    return "Guidance:\n- " + "\n- ".join(hints)


class AgentState(TypedDict):
    question: str
    guidance: str
    question_type: Literal["structured", "unstructured", "hybrid"]
    sql_result: Optional[str]
    rag_chunks: Optional[list[str]]
    synthesis: Optional[str]
    tool_calls: list[dict]
    iteration_count: int


def guidance_skill(state: AgentState) -> dict:
    return {"guidance": teaching_guidance_skill(state["question"])}


def query_parser(state: AgentState) -> dict:
    prompt = (
        f"Classify this clinical trial question as 'structured' (needs SQL/counts), "
        f"'unstructured' (needs protocol text), or 'hybrid' (needs both).\n"
        f"Context:\n{state.get('guidance', '')}\n\n"
        f"Question: {state['question']}\nType (one word):"
    )
    resp = llm.invoke(prompt)
    qtype = resp.content.strip().lower().split()[0].strip("'\"")
    if qtype not in ("structured", "unstructured", "hybrid"):
        qtype = "hybrid"
    return {"question_type": qtype}


def sql_executor(state: AgentState) -> dict:
    from agents.shared import execute_sql

    guidance = state.get("guidance", "")
    prompt = (
        f"Write a read-only SELECT query for: {state['question']}\n"
        f"Tables: {CATALOG}.{SCHEMA}.trials, .patients, .adverse_events, .lab_results, .site_performance, .protocol_amendments\n"
        f"{guidance}\n"
        f"Return ONLY the SQL statement, no explanation:"
    )
    resp = llm.invoke(prompt)
    sql = resp.content.strip().strip("```").strip("sql\n").strip()
    _rows, formatted = execute_sql(sql)
    result_text = f"SQL: {sql}\nResult:\n{formatted}"
    return {"sql_result": result_text, "tool_calls": state.get("tool_calls", []) + [{"function": "sql_executor", "query": sql}]}


def rag_retriever(state: AgentState) -> dict:
    vsc = VectorSearchClient(disable_notice=True)
    idx = vsc.get_index(index_name=VS_INDEX)
    resp = idx.similarity_search(query_text=state["question"], columns=["rationale_text"], num_results=5)
    chunks = [row[0] for row in resp.get("result", {}).get("data_array", [])]
    return {"rag_chunks": chunks, "tool_calls": state.get("tool_calls", []) + [{"function": "rag_retriever"}]}


def synthesizer(state: AgentState) -> dict:
    context_parts = []
    if state.get("guidance"):
        context_parts.append(state["guidance"])
    if state.get("sql_result"):
        context_parts.append(f"SQL: {state['sql_result']}")
    if state.get("rag_chunks"):
        context_parts.append(f"Protocol text:\n" + "\n---\n".join(state["rag_chunks"][:5]))
    context = "\n\n".join(context_parts) or "(no context)"
    prompt = f"Context:\n{context}\n\nQuestion: {state['question']}\nProvide a precise clinical answer:"
    resp = llm.invoke(prompt)
    return {"synthesis": resp.content}


def validator(state: AgentState) -> dict:
    if state.get("iteration_count", 0) >= 2:
        return {}
    prompt = f"Is this answer complete and accurate? Answer: {state.get('synthesis', '')}\nRespond YES or NO:"
    resp = llm.invoke(prompt)
    if "NO" in resp.content.upper() and state.get("iteration_count", 0) < 1:
        return {"iteration_count": state.get("iteration_count", 0) + 1}
    return {}


def route_by_type(state: AgentState) -> str:
    qt = state.get("question_type", "hybrid")
    if qt == "structured":
        return "sql_executor"
    elif qt == "unstructured":
        return "rag_retriever"
    return "sql_executor"


def after_structured(state: AgentState) -> str:
    if state.get("question_type") == "hybrid":
        return "rag_retriever"
    return "synthesizer"


graph = StateGraph(AgentState)
graph.add_node("guidance_skill", guidance_skill)
graph.add_node("query_parser", query_parser)
graph.add_node("sql_executor", sql_executor)
graph.add_node("rag_retriever", rag_retriever)
graph.add_node("synthesizer", synthesizer)
graph.add_node("validator", validator)

graph.set_entry_point("guidance_skill")
graph.add_edge("guidance_skill", "query_parser")
graph.add_conditional_edges("query_parser", route_by_type, {"sql_executor": "sql_executor", "rag_retriever": "rag_retriever"})
graph.add_conditional_edges("sql_executor", after_structured, {"rag_retriever": "rag_retriever", "synthesizer": "synthesizer"})
graph.add_edge("rag_retriever", "synthesizer")
graph.add_edge("synthesizer", "validator")
graph.add_edge("validator", END)

agent = graph.compile()


def invoke(question: str) -> dict:
    _token_accumulator[0] = 0
    result = agent.invoke(
        {
            "question": question,
            "guidance": "",
            "tool_calls": [],
            "iteration_count": 0,
        }
    )
    token_count = _token_accumulator[0]
    if token_count == 0:
        total_text = len(question) + len(result.get("synthesis") or "") + len(result.get("sql_result") or "")
        total_text += sum(len(c) for c in (result.get("rag_chunks") or []))
        token_count = total_text // 4
    return {
        "answer": result.get("synthesis", ""),
        "guidance": result.get("guidance"),
        "question_type": result.get("question_type"),
        "tool_calls": result.get("tool_calls", []),
        "rag_chunks": result.get("rag_chunks"),
        "sql_result": result.get("sql_result"),
        "token_count": token_count,
    }
