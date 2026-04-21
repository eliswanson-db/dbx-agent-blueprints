"""A-07: LangGraph + DSPy Hybrid -- Graph orchestration with optimized nodes.

LangGraph provides the graph structure and state management.
DSPy modules live inside graph nodes for optimizable sub-tasks.
"""
import os
from typing import Optional, TypedDict

import dspy
from databricks_langchain import ChatDatabricks
from databricks.vector_search.client import VectorSearchClient
from langgraph.graph import END, StateGraph

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-6")
CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
VS_INDEX = f"{CATALOG}.{SCHEMA}.vs_protocols_dense"

lm = dspy.LM(f"databricks/{LLM_ENDPOINT}", temperature=0.1, max_tokens=1024)
dspy.configure(lm=lm)

llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
vsc = VectorSearchClient(disable_notice=True)


class HybridState(TypedDict):
    question: str
    sub_questions: Optional[list[str]]
    rag_context: Optional[str]
    sql_context: Optional[str]
    answer: Optional[str]


class DecomposeSignature(dspy.Signature):
    """Break a complex clinical question into 1-3 simpler sub-questions."""
    question: str = dspy.InputField()
    sub_questions: str = dspy.OutputField(desc="Newline-separated sub-questions")


class SynthesizeSignature(dspy.Signature):
    """Synthesize evidence into a precise clinical answer."""
    question: str = dspy.InputField()
    evidence: str = dspy.InputField(desc="Combined RAG and SQL context")
    answer: str = dspy.OutputField(desc="Clinically precise answer with citations")
    reasoning: str = dspy.OutputField(desc="Step-by-step reasoning")


decomposer = dspy.ChainOfThought(DecomposeSignature)
synthesizer = dspy.ChainOfThought(SynthesizeSignature)


def decompose_node(state: HybridState) -> dict:
    result = decomposer(question=state["question"])
    subs = [s.strip() for s in result.sub_questions.split("\n") if s.strip()][:3]
    return {"sub_questions": subs if subs else [state["question"]]}


def retrieve_node(state: HybridState) -> dict:
    all_chunks = []
    idx = vsc.get_index(index_name=VS_INDEX)
    for sq in (state.get("sub_questions") or [state["question"]]):
        resp = idx.similarity_search(query_text=sq, columns=["rationale_text"], num_results=3)
        chunks = [row[0] for row in resp.get("result", {}).get("data_array", [])]
        all_chunks.extend(chunks)
    return {"rag_context": "\n\n---\n\n".join(all_chunks[:8])}


def sql_node(state: HybridState) -> dict:
    from agents.shared import execute_sql

    prompt = (
        f"Write a read-only SQL query for: {state['question']}\n"
        f"Tables: {CATALOG}.{SCHEMA}.(trials, patients, adverse_events, lab_results, site_performance, protocol_amendments)\n"
        f"Return ONLY the SQL statement, no explanation:"
    )
    resp = llm.invoke(prompt)
    sql = resp.content.strip().strip("```").strip("sql\n").strip()
    _rows, formatted = execute_sql(sql)
    return {"sql_context": f"SQL: {sql}\nResult:\n{formatted}"}


def synthesize_node(state: HybridState) -> dict:
    evidence = f"RAG:\n{state.get('rag_context', '(none)')}\n\nSQL:\n{state.get('sql_context', '(none)')}"
    result = synthesizer(question=state["question"], evidence=evidence)
    return {"answer": result.answer}


graph = StateGraph(HybridState)
graph.add_node("decompose", decompose_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("sql", sql_node)
graph.add_node("synthesize", synthesize_node)

graph.set_entry_point("decompose")
graph.add_edge("decompose", "retrieve")
graph.add_edge("decompose", "sql")
graph.add_edge("retrieve", "synthesize")
graph.add_edge("sql", "synthesize")
graph.add_edge("synthesize", END)

agent = graph.compile()


def invoke(question: str) -> dict:
    result = agent.invoke({"question": question})
    return {
        "answer": result.get("answer", ""),
        "sub_questions": result.get("sub_questions"),
        "rag_context": result.get("rag_context"),
        "sql_context": result.get("sql_context"),
    }
