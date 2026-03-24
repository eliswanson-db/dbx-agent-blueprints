"""A-06: Planner-Executor Multi-Agent -- Plans make reasoning explicit and auditable.

Three-agent architecture:
- Planner: generates JSON execution plan
- Executor: runs each step, passing results forward
- Critic: reviews answer, decides whether to replan
"""
import json, os
from databricks_langchain import ChatDatabricks
from databricks.vector_search.client import VectorSearchClient
from langgraph.graph import END, StateGraph
from typing import Optional, TypedDict

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
CATALOG = os.getenv("CATALOG", "agentbench")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
VS_INDEX = f"{CATALOG}.{SCHEMA}.protocol_amendments_vs_index"

llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
vsc = VectorSearchClient(disable_notice=True)


class PlanState(TypedDict):
    question: str
    plan: Optional[list[dict]]
    step_results: list[str]
    answer: Optional[str]
    critique: Optional[str]
    replan_count: int


PLAN_PROMPT = """Create a JSON execution plan to answer this clinical trial question.
Each step has: {{"step": N, "tool": "sql"|"rag"|"genie", "query": "..."}}
Tables: {catalog}.{schema}.(trials, patients, adverse_events, lab_results, site_performance, protocol_amendments)
RAG index has protocol amendment rationale text.
Max 5 steps. Return ONLY valid JSON array.

Question: {{question}}
Plan:"""


def planner(state: PlanState) -> dict:
    prompt = PLAN_PROMPT.format(catalog=CATALOG, schema=SCHEMA).replace("{question}", state["question"])
    if state.get("critique"):
        prompt += f"\n\nPrevious critique: {state['critique']}\nRevise the plan:"
    resp = llm.invoke(prompt)
    text = resp.content.strip().strip("```").strip("json\n")
    try:
        plan = json.loads(text)
    except json.JSONDecodeError:
        plan = [{"step": 1, "tool": "rag", "query": state["question"]}]
    return {"plan": plan}


def executor(state: PlanState) -> dict:
    results = []
    for step in (state.get("plan") or [])[:5]:
        tool, query = step.get("tool", "rag"), step.get("query", state["question"])
        if tool == "rag":
            idx = vsc.get_index(index_name=VS_INDEX)
            resp = idx.similarity_search(query_text=query, columns=["rationale_text"], num_results=3)
            chunks = [row[0] for row in resp.get("result", {}).get("data_array", [])]
            results.append("\n".join(chunks[:3]))
        elif tool == "sql":
            results.append(f"[SQL proposed: {query}]")
        else:
            results.append(f"[{tool}: {query}]")

    evidence = "\n---\n".join(results) or "(no evidence)"
    answer_resp = llm.invoke(f"Evidence:\n{evidence}\n\nQuestion: {state['question']}\nAnswer:")
    return {"step_results": results, "answer": answer_resp.content}


def critic(state: PlanState) -> dict:
    if state.get("replan_count", 0) >= 2:
        return {}
    prompt = f"Is this answer complete? Answer: {state.get('answer', '')}\nRespond PASS or FAIL with reason:"
    resp = llm.invoke(prompt)
    if "FAIL" in resp.content.upper():
        return {"critique": resp.content, "replan_count": state.get("replan_count", 0) + 1}
    return {"critique": None}


def should_replan(state: PlanState) -> str:
    if state.get("critique") and state.get("replan_count", 0) < 2:
        return "planner"
    return END


graph = StateGraph(PlanState)
graph.add_node("planner", planner)
graph.add_node("executor", executor)
graph.add_node("critic", critic)
graph.set_entry_point("planner")
graph.add_edge("planner", "executor")
graph.add_edge("executor", "critic")
graph.add_conditional_edges("critic", should_replan, {"planner": "planner", END: END})

agent = graph.compile()


def invoke(question: str) -> dict:
    result = agent.invoke({"question": question, "step_results": [], "replan_count": 0})
    return {
        "answer": result.get("answer", ""),
        "plan": result.get("plan"),
        "step_results": result.get("step_results", []),
        "replan_count": result.get("replan_count", 0),
    }
