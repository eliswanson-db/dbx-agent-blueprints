"""A-01: ReAct Agent -- LLM reasons then acts, selecting from UC function toolkit.

Uses UCFunctionToolkit for tool-calling with clinical trial UC functions
and LangGraph's create_react_agent for the reasoning loop.
"""
import os
from databricks_langchain import ChatDatabricks, UCFunctionToolkit
from langgraph.prebuilt import create_react_agent

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
CATALOG = os.getenv("CATALOG", "agentbench")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")

UC_FUNCTION_NAMES = [
    f"{CATALOG}.{SCHEMA}.get_ae_summary",
    f"{CATALOG}.{SCHEMA}.get_enrollment_stats",
    f"{CATALOG}.{SCHEMA}.get_lab_summary",
    f"{CATALOG}.{SCHEMA}.get_site_summary",
    f"{CATALOG}.{SCHEMA}.get_trial_overview",
    f"{CATALOG}.{SCHEMA}.get_amendment_history",
    f"{CATALOG}.{SCHEMA}.search_trials",
    f"{CATALOG}.{SCHEMA}.compare_arms",
]

SYSTEM_PROMPT = (
    "You are a clinical trial analyst with access to Unity Catalog functions. "
    "Think step-by-step: reason about what data you need, call the appropriate tool, "
    "observe the result, and repeat until you can provide a complete answer. "
    "Cite specific data points from tool outputs."
)

llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
uc_toolkit = UCFunctionToolkit(function_names=UC_FUNCTION_NAMES)
tools = uc_toolkit.tools

react_agent = create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)


def invoke(question: str) -> dict:
    """Run the ReAct agent and return answer + tool call trace."""
    result = react_agent.invoke({"messages": [{"role": "user", "content": question}]})
    messages = result.get("messages", [])
    answer = messages[-1].content if messages else ""
    tool_calls = [
        {"function": m.name, "args": getattr(m, "artifact", {})}
        for m in messages if hasattr(m, "name") and m.name
    ]
    return {"answer": answer, "tool_calls": tool_calls}
