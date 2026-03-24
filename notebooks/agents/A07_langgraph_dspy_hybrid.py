# Databricks notebook source
# MAGIC %md
# MAGIC # A-07: LangGraph + DSPy Hybrid
# MAGIC
# MAGIC Combine **LangGraph** for graph orchestration and state management with **DSPy** for optimizable sub-task nodes. LangGraph handles routing and state transitions; DSPy modules inside nodes (decompose, synthesize) can be independently optimized with `BootstrapFewShot` or `MIPROv2`.
# MAGIC
# MAGIC **Teaching Point:** Graph + optimization is the frontier: you get deterministic control flow *and* data-driven prompt tuning within each node. The tradeoff: complexity in testing, debugging, and explaining to stakeholders what "the optimizer changed."
# MAGIC
# MAGIC **Eval Focus:** Before/after optimization comparison on the same graph topology. Per-node quality (decomposition accuracy, synthesis precision) plus end-to-end Correctness.

# COMMAND ----------

# MAGIC %pip install -U -qqqq langgraph dspy databricks-langchain databricks-vectorsearch mlflow databricks-sdk langchain-core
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
# MAGIC **Why hybrid?** LangGraph gives you explicit state and routing; DSPy gives you optimizable prompts. A decompose node that uses `ChainOfThought` can be tuned to produce better sub-questions; a synthesize node can be tuned to produce more precise answers--all without changing the graph topology.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import dspy
import mlflow
from typing import Optional, TypedDict
from langgraph.graph import END, StateGraph

LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.protocol_amendments_vs_index"

lm = dspy.LM(f"databricks/{LLM_ENDPOINT}", temperature=0.1, max_tokens=1024)
dspy.configure(lm=lm)
mlflow.dspy.autolog()

llm = get_llm()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Build a `StateGraph` with DSPy-powered nodes:
# MAGIC 1. **Decompose** (DSPy `ChainOfThought`): break complex questions into sub-questions
# MAGIC 2. **Retrieve**: vector search for each sub-question
# MAGIC 3. **SQL**: generate SQL for structured aspects
# MAGIC 4. **Synthesize** (DSPy `ChainOfThought`): combine all evidence into a final answer

# COMMAND ----------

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
synthesizer_dspy = dspy.ChainOfThought(SynthesizeSignature)


class HybridState(TypedDict):
    question: str
    sub_questions: Optional[list[str]]
    rag_context: Optional[str]
    sql_context: Optional[str]
    answer: Optional[str]
    tool_calls: list[dict]


def decompose_node(state: HybridState) -> dict:
    result = decomposer(question=state["question"])
    subs = [s.strip() for s in result.sub_questions.split("\n") if s.strip()][:3]
    return {"sub_questions": subs if subs else [state["question"]]}


def retrieve_node(state: HybridState) -> dict:
    all_chunks = []
    for sq in (state.get("sub_questions") or [state["question"]]):
        rows = vs_search(PROTOCOL_VS_INDEX, sq, ["rationale_text"], num_results=3)
        all_chunks.extend([r.get("rationale_text", "") for r in rows])
    return {
        "rag_context": format_chunks(all_chunks[:8]),
        "tool_calls": state.get("tool_calls", []) + [{"function": "rag_retriever", "sub_questions": state.get("sub_questions")}],
    }


def sql_node(state: HybridState) -> dict:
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
    return {
        "sql_context": result,
        "tool_calls": state.get("tool_calls", []) + [{"function": "sql_executor", "sql": sql}],
    }


def synthesize_node(state: HybridState) -> dict:
    evidence = f"RAG:\n{state.get('rag_context', '(none)')}\n\nSQL:\n{state.get('sql_context', '(none)')}"
    result = synthesizer_dspy(question=state["question"], evidence=evidence)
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


def _approach(question: str) -> BenchmarkPrediction:
    result = agent.invoke({"question": question, "tool_calls": []})
    return BenchmarkPrediction(
        answer=result.get("answer", ""),
        retrieved_context=[result.get("rag_context", "")],
        sql_generated=result.get("sql_context"),
        tool_calls=result.get("tool_calls", []),
    )


predict_fn = make_predict_fn(_approach, "A07")

demo = predict_fn("What are the most common adverse events in Phase III NSCLC trials, and what do the protocol amendments say about dose modifications?")
print(demo["answer"][:1200])

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Check the sub-questions produced by the DSPy decomposer. Are they well-targeted? Does the synthesizer properly integrate both RAG and SQL evidence? Compare with A02 (pure LangGraph) and A03 (pure DSPy).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC **Scenario: decomposition over-splits.** Ask a simple question that doesn't need decomposition. The decomposer may produce redundant sub-questions, leading to wasted retrieval and diluted context in synthesis.

# COMMAND ----------

simple_q = "How many trials are in Phase III?"
out = predict_fn(simple_q)
print(f"Sub-questions generated: {out.get('tool_calls', [{}])[0].get('sub_questions', [])}")
print(f"Answer: {out['answer'][:600]}")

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

import dspy, mlflow
from typing import Optional, TypedDict
from langgraph.graph import END, StateGraph

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.protocol_amendments_vs_index"
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"

lm = dspy.LM(f"databricks/{LLM_ENDPOINT}", temperature=0.1, max_tokens=1024)
dspy.configure(lm=lm)
llm = get_llm()

class DecomposeSignature(dspy.Signature):
    """Break a complex clinical question into sub-questions."""
    question: str = dspy.InputField()
    sub_questions: str = dspy.OutputField(desc="Newline-separated sub-questions")

class SynthesizeSignature(dspy.Signature):
    """Synthesize evidence into a clinical answer."""
    question: str = dspy.InputField()
    evidence: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Precise answer")
    reasoning: str = dspy.OutputField()

decomposer = dspy.ChainOfThought(DecomposeSignature)
synthesizer_dspy = dspy.ChainOfThought(SynthesizeSignature)

class HybridState(TypedDict):
    question: str
    sub_questions: Optional[list[str]]
    rag_context: Optional[str]
    sql_context: Optional[str]
    answer: Optional[str]
    tool_calls: list[dict]

def decompose_node(state):
    r = decomposer(question=state["question"])
    subs = [s.strip() for s in r.sub_questions.split("\n") if s.strip()][:3]
    return {"sub_questions": subs or [state["question"]]}

def retrieve_node(state):
    chunks = []
    for sq in (state.get("sub_questions") or [state["question"]]):
        rows = vs_search(PROTOCOL_VS_INDEX, sq, ["rationale_text"], num_results=3)
        chunks.extend([r.get("rationale_text", "") for r in rows])
    return {"rag_context": format_chunks(chunks[:8]), "tool_calls": state.get("tool_calls", []) + [{"function": "rag"}]}

def sql_node(state):
    r = llm.invoke(f"SELECT for: {state['question']}\nTables: {catalog}.{schema}.(trials, patients, adverse_events, lab_results, site_performance, protocol_amendments)\nSQL:")
    sql = r.content.strip().strip("```").strip("sql\n")
    try: result = format_rows_as_text(execute_read_sql(sql, catalog, schema), max_chars=4_000)
    except Exception as e: result = f"(error: {e})"
    return {"sql_context": result, "tool_calls": state.get("tool_calls", []) + [{"function": "sql"}]}

def synthesize_node(state):
    evidence = f"RAG:\n{state.get('rag_context', '')}\nSQL:\n{state.get('sql_context', '')}"
    r = synthesizer_dspy(question=state["question"], evidence=evidence)
    return {"answer": r.answer}

g = StateGraph(HybridState)
g.add_node("decompose", decompose_node); g.add_node("retrieve", retrieve_node)
g.add_node("sql", sql_node); g.add_node("synthesize", synthesize_node)
g.set_entry_point("decompose")
g.add_edge("decompose", "retrieve"); g.add_edge("decompose", "sql")
g.add_edge("retrieve", "synthesize"); g.add_edge("sql", "synthesize")
g.add_edge("synthesize", END)
agent = g.compile()

def _approach(question):
    r = agent.invoke({"question": question, "tool_calls": []})
    return BenchmarkPrediction(answer=r.get("answer", ""), retrieved_context=[r.get("rag_context", "")], sql_generated=r.get("sql_context"), tool_calls=r.get("tool_calls", []))

predict_fn = make_predict_fn(_approach, "A07")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]

mlflow.set_experiment("/Shared/agentbench/A07_langgraph_dspy_hybrid")
with mlflow.start_run(run_name="A07_langgraph_dspy_hybrid"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("A07"))
display(results.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary
# MAGIC
# MAGIC Compare with A02 (pure LangGraph) and A03 (pure DSPy). The hybrid should show the best of both: structured routing from LangGraph and calibrated prompts from DSPy. If not, the decomposer or synthesizer may need more optimization data.
