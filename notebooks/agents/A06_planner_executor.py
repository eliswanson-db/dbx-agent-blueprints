# Databricks notebook source
# MAGIC %md
# MAGIC # A-06: Planner-Executor-Critic
# MAGIC
# MAGIC A three-stage pipeline: **Planner** generates a JSON execution plan, **Executor** runs each step (SQL, RAG, Genie), and **Critic** reviews the answer and optionally triggers a replan (max 2 iterations). This makes reasoning explicit and auditable--every step is a logged artifact.
# MAGIC
# MAGIC **Teaching Point:** Plans make the agent's strategy inspectable *before* execution. This enables human-in-the-loop review, cost estimation, and safety checks on the plan itself. The Critic adds self-correction without the fragility of open-ended ReAct loops.
# MAGIC
# MAGIC **Eval Focus:** Plan quality (are steps relevant?), answer Correctness, replan trigger rate, and total latency vs. single-pass agents.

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
# MAGIC **Three-agent decomposition** separates *what to do* (Planner), *doing it* (Executor), and *was it good enough?* (Critic). Each agent has a focused, evaluable responsibility. The Critic's replan trigger acts as a quality gate without unbounded loops.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import json
import mlflow
from typing import Optional, TypedDict
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

mlflow.langchain.autolog()

llm = get_llm()
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"

PLAN_PROMPT = """Create a JSON execution plan to answer this clinical trial question.
Each step: {{"step": N, "tool": "sql"|"rag", "query": "..."}}
Tables: {catalog}.{schema}.(trials, patients, adverse_events, lab_results, site_performance, protocol_amendments)
RAG index has protocol amendment rationale text. Max 5 steps.
Return ONLY valid JSON array.

Question: {{question}}
Plan:"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation

# COMMAND ----------

class PlanState(TypedDict):
    question: str
    plan: Optional[list[dict]]
    step_results: list[str]
    answer: Optional[str]
    critique: Optional[str]
    replan_count: int


def planner(state: PlanState) -> dict:
    prompt = PLAN_PROMPT.format(catalog=catalog, schema=schema).replace("{question}", state["question"])
    if state.get("critique"):
        prompt += f"\n\nPrevious critique: {state['critique']}\nRevise the plan:"
    resp = llm.invoke([HumanMessage(content=prompt)])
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
        if tool == "sql":
            try:
                rows = execute_read_sql(query, catalog, schema)
                results.append(format_rows_as_text(rows, max_chars=4_000))
            except Exception as e:
                results.append(f"(SQL error: {e})")
        else:
            rag_rows = vs_search(PROTOCOL_VS_INDEX, query, ["rationale_text"], num_results=3)
            results.append(format_chunks([r.get("rationale_text", "") for r in rag_rows]))

    evidence = "\n---\n".join(results) or "(no evidence)"
    resp = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT_CLINICAL),
        HumanMessage(content=f"Evidence:\n{evidence}\n\nQuestion: {state['question']}\nAnswer:"),
    ])
    return {"step_results": results, "answer": resp.content if isinstance(resp.content, str) else str(resp.content)}


def critic(state: PlanState) -> dict:
    if state.get("replan_count", 0) >= 2:
        return {}
    resp = llm.invoke([HumanMessage(
        content=f"Review this answer for completeness and accuracy.\nQuestion: {state['question']}\nAnswer: {state.get('answer', '')}\nRespond PASS or FAIL with a brief reason:"
    )])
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


def _approach(question: str) -> BenchmarkPrediction:
    result = agent.invoke({"question": question, "step_results": [], "replan_count": 0})
    return BenchmarkPrediction(
        answer=result.get("answer", ""),
        retrieved_context=result.get("step_results", []),
        tool_calls=[{"plan": result.get("plan"), "replan_count": result.get("replan_count", 0)}],
    )


predict_fn = make_predict_fn(_approach, "A06")

demo = predict_fn("Compare adverse event rates across Phase III NSCLC trials by treatment arm.")
print(demo["answer"][:1200])
print("\nPlan:", demo.get("tool_calls", [{}])[0].get("plan", []))

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Inspect the plan JSON in the tool_calls metadata. Is each step relevant? Does the executor produce useful evidence for each step? Count replan triggers--more than 1 suggests the planner's first attempt is consistently weak.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC **Scenario: critic triggers unnecessary replan.** Ask a straightforward question that the first pass answers correctly. A overly strict critic may still flag it, wasting an iteration. This demonstrates the cost of self-correction.

# COMMAND ----------

simple_q = "How many patients are enrolled across all trials?"
out = predict_fn(simple_q)
replan_count = (out.get("tool_calls") or [{}])[0].get("replan_count", 0)
print(f"Replan count: {replan_count} (should be 0 for simple questions)")
print(out["answer"][:800])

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

import json, mlflow
from typing import Optional, TypedDict
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
llm = get_llm()
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"

class PlanState(TypedDict):
    question: str
    plan: Optional[list[dict]]
    step_results: list[str]
    answer: Optional[str]
    critique: Optional[str]
    replan_count: int

PLAN_PROMPT = """Create a JSON plan: [{{"step": N, "tool": "sql"|"rag", "query": "..."}}]
Tables: {catalog}.{schema}.(trials, patients, adverse_events, lab_results, site_performance, protocol_amendments)
Max 5 steps. JSON only.
Question: {{question}}
Plan:"""

def planner(state):
    p = PLAN_PROMPT.format(catalog=catalog, schema=schema).replace("{question}", state["question"])
    if state.get("critique"): p += f"\nCritique: {state['critique']}\nRevise:"
    r = llm.invoke([HumanMessage(content=p)])
    t = r.content.strip().strip("```").strip("json\n")
    try: plan = json.loads(t)
    except: plan = [{"step": 1, "tool": "rag", "query": state["question"]}]
    return {"plan": plan}

def executor(state):
    results = []
    for s in (state.get("plan") or [])[:5]:
        tool, q = s.get("tool", "rag"), s.get("query", state["question"])
        if tool == "sql":
            try: results.append(format_rows_as_text(execute_read_sql(q, catalog, schema), max_chars=4_000))
            except Exception as e: results.append(f"(error: {e})")
        else: results.append(format_chunks([r.get("rationale_text", "") for r in vs_search(PROTOCOL_VS_INDEX, q, ["rationale_text"], num_results=3)]))
    r = llm.invoke([SystemMessage(content=SYSTEM_PROMPT_CLINICAL), HumanMessage(content=f"Evidence:\n{'---'.join(results)}\nQuestion: {state['question']}\nAnswer:")])
    return {"step_results": results, "answer": r.content if isinstance(r.content, str) else str(r.content)}

def critic(state):
    if state.get("replan_count", 0) >= 2: return {}
    r = llm.invoke(f"Review: {state.get('answer', '')}\nPASS or FAIL:")
    if "FAIL" in r.content.upper(): return {"critique": r.content, "replan_count": state.get("replan_count", 0) + 1}
    return {"critique": None}

def should_replan(state):
    return "planner" if state.get("critique") and state.get("replan_count", 0) < 2 else END

g = StateGraph(PlanState)
g.add_node("planner", planner); g.add_node("executor", executor); g.add_node("critic", critic)
g.set_entry_point("planner"); g.add_edge("planner", "executor"); g.add_edge("executor", "critic")
g.add_conditional_edges("critic", should_replan, {"planner": "planner", END: END})
agent = g.compile()

def _approach(question):
    r = agent.invoke({"question": question, "step_results": [], "replan_count": 0})
    return BenchmarkPrediction(answer=r.get("answer", ""), retrieved_context=r.get("step_results", []))

predict_fn = make_predict_fn(_approach, "A06")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/A06_planner_executor")
with mlflow.start_run(run_name="A06_planner_executor"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("A06"))
display(results.metrics)
