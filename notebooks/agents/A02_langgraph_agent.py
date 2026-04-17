# Databricks notebook source
# MAGIC %md
# MAGIC # A-02: LangGraph Multi-Step Agent
# MAGIC
# MAGIC A **StateGraph** with typed state, conditional routing, and a validator loop. Unlike ReAct (which relies on implicit scratchpad reasoning), this graph has **explicit node boundaries**: each capability is a separate, testable function with well-defined state transitions. The graph structure itself is the documentation.
# MAGIC
# MAGIC **Teaching Point:** Graph-based agents offer **deterministic routing** (edges are code, not LLM token-by-token decisions) while still allowing LLMs inside each node. The trade-off: you must predefine the graph topology; emergent multi-tool strategies require explicit conditional edges or hub-and-spoke patterns.
# MAGIC
# MAGIC **Eval Focus:** Per-node latency/quality in MLflow traces, end-to-end Correctness, and the validator's ability to trigger re-retrieval on low-quality first-pass answers.

# COMMAND ----------

# MAGIC %pip install -U -qqqq langgraph databricks-langchain databricks-vectorsearch mlflow databricks-sdk langchain-core
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1: Conceptual Framing
# MAGIC
# MAGIC **Graph-based orchestration** separates *what* the agent does (nodes) from *when* it transitions (edges). A `query_parser` node classifies the question; conditional edges route to `sql_executor`, `rag_retriever`, or both; a `synthesizer` merges evidence; a `validator` optionally loops back. Each node is independently testable and traceable in MLflow.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import mlflow
from typing import Literal, Optional, TypedDict
from langgraph.graph import END, StateGraph

mlflow.langchain.autolog()

llm = get_llm()
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"


class AgentState(TypedDict):
    question: str
    question_type: Literal["structured", "unstructured", "hybrid"]
    sql_result: Optional[str]
    rag_chunks: Optional[list[str]]
    synthesis: Optional[str]
    tool_calls: list[dict]
    iteration_count: int

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Build a `StateGraph` with nodes for query classification, SQL execution, RAG retrieval, synthesis, and validation. Conditional edges route by question type. The validator can trigger one retry loop.

# COMMAND ----------

def query_parser(state: AgentState) -> dict:
    resp = llm.invoke(
        f"Classify as 'structured', 'unstructured', or 'hybrid':\n{state['question']}\nType:"
    )
    qt = resp.content.strip().lower().split()[0].strip("'\"")
    return {"question_type": qt if qt in ("structured", "unstructured", "hybrid") else "hybrid"}


def sql_executor(state: AgentState) -> dict:
    resp = llm.invoke(
        f"Write a SELECT for: {state['question']}\n"
        f"Tables: {catalog}.{schema}.(trials, patients, adverse_events, lab_results, site_performance, protocol_amendments)\nSQL:"
    )
    sql = resp.content.strip().strip("```").strip("sql\n")
    try:
        rows = execute_read_sql(sql, catalog, schema)
        result = format_rows_as_text(rows, max_chars=4_000)
    except Exception as e:
        result = f"(SQL error: {e})"
    return {"sql_result": result, "tool_calls": state.get("tool_calls", []) + [{"function": "sql_executor", "query": sql}]}


def rag_retriever(state: AgentState) -> dict:
    rows = vs_search(PROTOCOL_VS_INDEX, state["question"], ["rationale_text"], num_results=5)
    chunks = [r.get("rationale_text", "") for r in rows]
    return {"rag_chunks": chunks, "tool_calls": state.get("tool_calls", []) + [{"function": "rag_retriever"}]}


def synthesizer(state: AgentState) -> dict:
    parts = []
    if state.get("sql_result"):
        parts.append(f"SQL result:\n{state['sql_result']}")
    if state.get("rag_chunks"):
        parts.append(f"Protocol text:\n{format_chunks(state['rag_chunks'][:5])}")
    context = "\n\n".join(parts) or "(no context)"
    resp = llm.invoke(f"Context:\n{context}\n\nQuestion: {state['question']}\nAnswer:")
    return {"synthesis": resp.content}


def validator(state: AgentState) -> dict:
    if state.get("iteration_count", 0) >= 2:
        return {}
    resp = llm.invoke(f"Is this complete and accurate?\nAnswer: {state.get('synthesis', '')}\nYES or NO:")
    if "NO" in resp.content.upper():
        return {"iteration_count": state.get("iteration_count", 0) + 1}
    return {}


def route_by_type(state):
    return "sql_executor" if state.get("question_type") == "structured" else (
        "rag_retriever" if state.get("question_type") == "unstructured" else "sql_executor"
    )


def after_sql(state):
    return "rag_retriever" if state.get("question_type") == "hybrid" else "synthesizer"


graph = StateGraph(AgentState)
graph.add_node("query_parser", query_parser)
graph.add_node("sql_executor", sql_executor)
graph.add_node("rag_retriever", rag_retriever)
graph.add_node("synthesizer", synthesizer)
graph.add_node("validator", validator)
graph.set_entry_point("query_parser")
graph.add_conditional_edges("query_parser", route_by_type, {"sql_executor": "sql_executor", "rag_retriever": "rag_retriever"})
graph.add_conditional_edges("sql_executor", after_sql, {"rag_retriever": "rag_retriever", "synthesizer": "synthesizer"})
graph.add_edge("rag_retriever", "synthesizer")
graph.add_edge("synthesizer", "validator")
graph.add_edge("validator", END)

agent = graph.compile()


def _approach(question: str) -> BenchmarkPrediction:
    result = agent.invoke({"question": question, "tool_calls": [], "iteration_count": 0})
    return BenchmarkPrediction(
        answer=result.get("synthesis", ""),
        tool_calls=result.get("tool_calls", []),
        retrieved_context=result.get("rag_chunks"),
        sql_generated=result.get("sql_result"),
    )


predict_fn = make_predict_fn(_approach, "A02")

demo = predict_fn("What are the key safety signals across Phase III NSCLC trials?")
print(demo["answer"][:1200])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Expert insight: **Tool schemas are the real API.** Small ambiguities in argument names or row shapes become systematic wrong-tool or wrong-arg failures. Also watch **duplicate tool calls**: the model often retries identical actions when the observation is empty--without a circuit breaker you burn latency and quota while the trace looks "busy but stuck."

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC Ask a hybrid question where the SQL executor generates an invalid query. The graph should still produce an answer via the RAG path, but the SQL branch contributes noise or error text. This demonstrates **graceful degradation** in graph agents vs. hard failure in sequential pipelines.

# COMMAND ----------

fail_q = "What is the correlation between screen fail rates and protocol amendment frequency?"
fail_out = predict_fn(fail_q)
print("=== Graph degradation demo ===")
print(fail_out["answer"][:1200])
print("\nTool calls:", fail_out.get("tool_calls", []))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 4: Evaluation Run
# MAGIC
# MAGIC Run `mlflow.genai.evaluate()` with the shared scorer set and log results.

# COMMAND ----------

# MAGIC %run ../evals/E01_scorer_definitions

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import mlflow
from typing import Literal, Optional, TypedDict
from langgraph.graph import END, StateGraph

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
llm = get_llm()
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"

class AgentState(TypedDict):
    question: str
    question_type: Literal["structured", "unstructured", "hybrid"]
    sql_result: Optional[str]
    rag_chunks: Optional[list[str]]
    synthesis: Optional[str]
    tool_calls: list[dict]
    iteration_count: int

def query_parser(state):
    resp = llm.invoke(f"Classify as 'structured', 'unstructured', or 'hybrid':\n{state['question']}\nType:")
    qt = resp.content.strip().lower().split()[0].strip("'\"")
    return {"question_type": qt if qt in ("structured", "unstructured", "hybrid") else "hybrid"}

def sql_executor(state):
    resp = llm.invoke(f"Write SELECT for: {state['question']}\nTables: {catalog}.{schema}.(trials, patients, adverse_events, lab_results, site_performance, protocol_amendments)\nSQL:")
    sql = resp.content.strip().strip("```").strip("sql\n")
    try:
        rows = execute_read_sql(sql, catalog, schema)
        result = format_rows_as_text(rows, max_chars=4_000)
    except Exception as e:
        result = f"(error: {e})"
    return {"sql_result": result, "tool_calls": state.get("tool_calls", []) + [{"function": "sql_executor"}]}

def rag_retriever(state):
    rows = vs_search(PROTOCOL_VS_INDEX, state["question"], ["rationale_text"], num_results=5)
    return {"rag_chunks": [r.get("rationale_text", "") for r in rows], "tool_calls": state.get("tool_calls", []) + [{"function": "rag_retriever"}]}

def synthesizer(state):
    parts = []
    if state.get("sql_result"): parts.append(f"SQL:\n{state['sql_result']}")
    if state.get("rag_chunks"): parts.append(f"RAG:\n{format_chunks(state['rag_chunks'][:5])}")
    resp = llm.invoke(f"Context:\n{'|'.join(parts)}\nQuestion: {state['question']}\nAnswer:")
    return {"synthesis": resp.content}

def validator(state):
    return {} if state.get("iteration_count", 0) >= 2 else {}

def route_by_type(state):
    return "sql_executor" if state.get("question_type") != "unstructured" else "rag_retriever"

def after_sql(state):
    return "rag_retriever" if state.get("question_type") == "hybrid" else "synthesizer"

g = StateGraph(AgentState)
g.add_node("query_parser", query_parser)
g.add_node("sql_executor", sql_executor)
g.add_node("rag_retriever", rag_retriever)
g.add_node("synthesizer", synthesizer)
g.add_node("validator", validator)
g.set_entry_point("query_parser")
g.add_conditional_edges("query_parser", route_by_type, {"sql_executor": "sql_executor", "rag_retriever": "rag_retriever"})
g.add_conditional_edges("sql_executor", after_sql, {"rag_retriever": "rag_retriever", "synthesizer": "synthesizer"})
g.add_edge("rag_retriever", "synthesizer")
g.add_edge("synthesizer", "validator")
g.add_edge("validator", END)
agent = g.compile()

def _approach(question):
    result = agent.invoke({"question": question, "tool_calls": [], "iteration_count": 0})
    return BenchmarkPrediction(answer=result.get("synthesis", ""), tool_calls=result.get("tool_calls", []), retrieved_context=result.get("rag_chunks"), sql_generated=result.get("sql_result"))

predict_fn = make_predict_fn(_approach, "A02")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/A02_langgraph_agent")
with mlflow.start_run(run_name="A02_langgraph_agent"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("A02"))
display(results.metrics)
