"""A-02: LangGraph Multi-Step Agent -- Graph-based orchestration with explicit state.

Nodes: query_parser, retrieval_router, sql_executor, rag_retriever, synthesizer, validator.
Edges: conditional routing based on question type classification.
"""
import json, os
from typing import Literal, Optional, TypedDict

from databricks_langchain import ChatDatabricks
from databricks.vector_search.client import VectorSearchClient
from langgraph.graph import END, StateGraph

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
CATALOG = os.getenv("CATALOG", "agentbench")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
VS_INDEX = f"{CATALOG}.{SCHEMA}.protocol_amendments_vs_index"

llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)


class AgentState(TypedDict):
    question: str
    question_type: Literal["structured", "unstructured", "hybrid"]
    sql_result: Optional[str]
    rag_chunks: Optional[list[str]]
    synthesis: Optional[str]
    tool_calls: list[dict]
    iteration_count: int


def query_parser(state: AgentState) -> dict:
    prompt = (
        f"Classify this clinical trial question as 'structured' (needs SQL/counts), "
        f"'unstructured' (needs protocol text), or 'hybrid' (needs both).\n"
        f"Question: {state['question']}\nType (one word):"
    )
    resp = llm.invoke(prompt)
    qtype = resp.content.strip().lower().split()[0].strip("'\"")
    if qtype not in ("structured", "unstructured", "hybrid"):
        qtype = "hybrid"
    return {"question_type": qtype}


def sql_executor(state: AgentState) -> dict:
    prompt = (
        f"Write a read-only SELECT query for: {state['question']}\n"
        f"Tables: {CATALOG}.{SCHEMA}.trials, .patients, .adverse_events, .lab_results, .site_performance, .protocol_amendments\n"
        f"SQL (only):"
    )
    resp = llm.invoke(prompt)
    sql = resp.content.strip().strip("```").strip("sql\n").strip()
    return {"sql_result": sql, "tool_calls": state.get("tool_calls", []) + [{"function": "sql_executor", "query": sql}]}


def rag_retriever(state: AgentState) -> dict:
    vsc = VectorSearchClient(disable_notice=True)
    idx = vsc.get_index(index_name=VS_INDEX)
    resp = idx.similarity_search(query_text=state["question"], columns=["rationale_text"], num_results=5)
    chunks = [row[0] for row in resp.get("result", {}).get("data_array", [])]
    return {"rag_chunks": chunks, "tool_calls": state.get("tool_calls", []) + [{"function": "rag_retriever"}]}


def synthesizer(state: AgentState) -> dict:
    context_parts = []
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
graph.add_node("query_parser", query_parser)
graph.add_node("sql_executor", sql_executor)
graph.add_node("rag_retriever", rag_retriever)
graph.add_node("synthesizer", synthesizer)
graph.add_node("validator", validator)

graph.set_entry_point("query_parser")
graph.add_conditional_edges("query_parser", route_by_type, {"sql_executor": "sql_executor", "rag_retriever": "rag_retriever"})
graph.add_conditional_edges("sql_executor", after_structured, {"rag_retriever": "rag_retriever", "synthesizer": "synthesizer"})
graph.add_edge("rag_retriever", "synthesizer")
graph.add_edge("synthesizer", "validator")
graph.add_edge("validator", END)

agent = graph.compile()


def invoke(question: str) -> dict:
    result = agent.invoke({"question": question, "tool_calls": [], "iteration_count": 0})
    return {
        "answer": result.get("synthesis", ""),
        "question_type": result.get("question_type"),
        "tool_calls": result.get("tool_calls", []),
        "rag_chunks": result.get("rag_chunks"),
        "sql_result": result.get("sql_result"),
    }
