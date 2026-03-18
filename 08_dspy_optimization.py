# Databricks notebook source
# MAGIC %md
# MAGIC # DSPy Agent Optimization
# MAGIC
# MAGIC This notebook demonstrates how to optimize a DSPy RAG agent using `MIPROv2`:
# MAGIC
# MAGIC **What it does:**
# MAGIC - Defines a DSPy RAG module with Databricks Vector Search retrieval
# MAGIC - Creates an evaluation dataset of Databricks questions
# MAGIC - Evaluates baseline (unoptimized) performance
# MAGIC - Runs `MIPROv2` to optimize prompts and few-shot examples
# MAGIC - Compares pre vs. post optimization performance
# MAGIC - Saves and loads the optimized program
# MAGIC
# MAGIC ```mermaid
# MAGIC graph LR
# MAGIC     Baseline[Baseline RAG Module] --> Eval1[Evaluate Baseline]
# MAGIC     Eval1 --> Optimizer[MIPROv2 Optimizer]
# MAGIC     TrainSet[Training Examples] --> Optimizer
# MAGIC     Optimizer --> Optimized[Optimized RAG Module]
# MAGIC     Optimized --> Eval2[Evaluate Optimized]
# MAGIC     Eval2 --> Compare[Compare Results]
# MAGIC ```

# COMMAND ----------

# MAGIC %pip install -U -qqqq dspy databricks-vectorsearch mlflow-skinny[databricks] databricks-agents
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

############################################
# Configuration
############################################
VECTOR_SEARCH_INDEX = "eswanson.rag_chatbot.databricks_docs_course_example"
LLM_ENDPOINT_NAME = "databricks-claude-sonnet-4-5"
TEXT_COLUMN = "content"
NUM_RESULTS = 5

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup DSPy and Retrieval

# COMMAND ----------

import dspy
import mlflow
from databricks.vector_search.client import VectorSearchClient

mlflow.dspy.autolog()

lm = dspy.LM(f"databricks/{LLM_ENDPOINT_NAME}", temperature=0.1, max_tokens=1024)
dspy.configure(lm=lm)

vsc = VectorSearchClient(disable_notice=True)
vs_index = vsc.get_index(index_name=VECTOR_SEARCH_INDEX)

def retrieve_context(query: str, num_results: int = NUM_RESULTS) -> str:
    results = vs_index.similarity_search(
        query_text=query,
        columns=[TEXT_COLUMN],
        num_results=num_results,
    )
    docs = [row[0] for row in results["result"]["data_array"]]
    return "\n\n---\n\n".join(docs)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define the RAG Module to Optimize

# COMMAND ----------

class DatabricksRAG(dspy.Module):
    def __init__(self):
        self.generate = dspy.ChainOfThought("context, question -> answer")

    def forward(self, question: str) -> dspy.Prediction:
        context = retrieve_context(question)
        return self.generate(context=context, question=question)

rag = DatabricksRAG()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create the Evaluation Dataset
# MAGIC
# MAGIC We define a set of Databricks questions with expected answers for both training and evaluation.

# COMMAND ----------

trainset = [
    dspy.Example(
        question="What is Delta Lake?",
        answer="Delta Lake is an open-source storage layer that brings ACID transactions to Apache Spark and big data workloads."
    ).with_inputs("question"),
    dspy.Example(
        question="How does Unity Catalog work?",
        answer="Unity Catalog provides centralized governance for data and AI assets across Databricks workspaces, with fine-grained access controls."
    ).with_inputs("question"),
    dspy.Example(
        question="What is a Databricks cluster?",
        answer="A Databricks cluster is a set of computation resources and configurations on which you run data engineering, data science, and data analytics workloads."
    ).with_inputs("question"),
    dspy.Example(
        question="How do Databricks notebooks work?",
        answer="Databricks notebooks are collaborative, interactive documents that support multiple languages and allow you to run code, visualize results, and share insights."
    ).with_inputs("question"),
    dspy.Example(
        question="What is MLflow on Databricks?",
        answer="MLflow is an open-source platform for managing the end-to-end machine learning lifecycle, including experiment tracking, model packaging, and deployment."
    ).with_inputs("question"),
    dspy.Example(
        question="What are Databricks Workflows?",
        answer="Databricks Workflows is a fully managed orchestration service for running data processing and machine learning pipelines as jobs."
    ).with_inputs("question"),
    dspy.Example(
        question="How does Databricks SQL work?",
        answer="Databricks SQL provides a SQL-native interface for running queries against your lakehouse data using serverless or classic SQL warehouses."
    ).with_inputs("question"),
    dspy.Example(
        question="What is a Databricks workspace?",
        answer="A Databricks workspace is an environment for accessing all of your Databricks assets including notebooks, libraries, dashboards, and experiments."
    ).with_inputs("question"),
    dspy.Example(
        question="How do you use Delta Live Tables?",
        answer="Delta Live Tables is a declarative framework for building reliable data pipelines. You define transformations as SQL or Python queries and DLT manages orchestration, quality, and error handling."
    ).with_inputs("question"),
    dspy.Example(
        question="What is the Databricks Feature Store?",
        answer="The Databricks Feature Store allows you to create, discover, and share features for machine learning models, with lineage tracking and online serving capabilities."
    ).with_inputs("question"),
]

devset = [
    dspy.Example(
        question="How do you create a serving endpoint in Databricks?",
        answer="You can create a model serving endpoint through the Databricks UI, REST API, or SDK to serve ML models for real-time inference."
    ).with_inputs("question"),
    dspy.Example(
        question="What is the Databricks lakehouse?",
        answer="The Databricks lakehouse combines the best of data warehouses and data lakes into a single platform with open standards and governance."
    ).with_inputs("question"),
    dspy.Example(
        question="How does Photon engine work?",
        answer="Photon is a Databricks-native vectorized query engine written in C++ that accelerates SQL and DataFrame workloads on Delta Lake."
    ).with_inputs("question"),
    dspy.Example(
        question="What is Auto Loader in Databricks?",
        answer="Auto Loader incrementally and efficiently processes new data files as they arrive in cloud storage using Structured Streaming."
    ).with_inputs("question"),
    dspy.Example(
        question="How do you manage secrets in Databricks?",
        answer="Databricks provides a secrets utility (dbutils.secrets) and secret scopes to securely store and access sensitive credentials."
    ).with_inputs("question"),
]

print(f"Training set: {len(trainset)} examples")
print(f"Dev set: {len(devset)} examples")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define the Evaluation Metric
# MAGIC
# MAGIC We use an LLM-as-judge metric to assess whether the predicted answer is semantically
# MAGIC consistent with the expected answer and the question.

# COMMAND ----------

class AnswerCorrectness(dspy.Signature):
    """Judge whether the predicted answer is correct given the question and gold answer.
    Return 'yes' if correct, 'no' if incorrect."""
    question: str = dspy.InputField()
    gold_answer: str = dspy.InputField()
    predicted_answer: str = dspy.InputField()
    correct: str = dspy.OutputField(desc="'yes' or 'no'")

judge = dspy.ChainOfThought(AnswerCorrectness)

def answer_metric(example, pred, trace=None):
    result = judge(
        question=example.question,
        gold_answer=example.answer,
        predicted_answer=pred.answer,
    )
    score = result.correct.strip().lower().startswith("yes")
    if trace is not None:
        return score
    return score

# COMMAND ----------

# MAGIC %md
# MAGIC ## Evaluate Baseline Performance

# COMMAND ----------

evaluate = dspy.Evaluate(
    devset=devset,
    metric=answer_metric,
    num_threads=4,
    display_progress=True,
    display_table=5,
)

print("=" * 80)
print("Baseline (Unoptimized) Performance")
print("=" * 80)
baseline_score = evaluate(rag)
print(f"\nBaseline score: {baseline_score}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optimize with MIPROv2
# MAGIC
# MAGIC MIPROv2 optimizes prompts by generating and testing instruction candidates
# MAGIC and few-shot example selections. This may take several minutes.

# COMMAND ----------

optimizer = dspy.MIPROv2(
    metric=answer_metric,
    auto="light",
    num_threads=4,
)

optimized_rag = optimizer.compile(
    rag,
    trainset=trainset,
    max_bootstrapped_demos=2,
    max_labeled_demos=2,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Evaluate Optimized Performance

# COMMAND ----------

print("=" * 80)
print("Optimized Performance")
print("=" * 80)
optimized_score = evaluate(optimized_rag)
print(f"\nOptimized score: {optimized_score}")

# COMMAND ----------

print("=" * 80)
print("Comparison")
print("=" * 80)
print(f"Baseline score:  {baseline_score}")
print(f"Optimized score: {optimized_score}")
improvement = optimized_score - baseline_score
print(f"Improvement:     {improvement:+.1f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inspect Optimized Prompts

# COMMAND ----------

dspy.inspect_history(n=1)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save and Load the Optimized Program

# COMMAND ----------

optimized_rag.save("optimized_databricks_rag.json")
print("Optimized program saved to optimized_databricks_rag.json")

# COMMAND ----------

loaded_rag = DatabricksRAG()
loaded_rag.load("optimized_databricks_rag.json")

result = loaded_rag(question="What is Delta Lake?")
print(f"Loaded model answer: {result.answer}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test the Optimized Agent with ResponsesAgent Wrapper
# MAGIC
# MAGIC Demonstrating how to deploy the optimized module via ResponsesAgent.

# COMMAND ----------

from typing import Generator
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

class OptimizedDSPyResponsesAgent(ResponsesAgent):
    def __init__(self, dspy_module):
        self.module = dspy_module

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        question = self._extract_question(request)
        result = self.module(question=question)
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(text=result.answer, id="msg_001")]
        )

    def predict_stream(
        self, request: ResponsesAgentRequest
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        question = self._extract_question(request)
        result = self.module(question=question)
        yield ResponsesAgentStreamEvent(
            **self.create_text_delta(delta=result.answer, item_id="resp_001")
        )

    @staticmethod
    def _extract_question(request: ResponsesAgentRequest) -> str:
        for item in reversed(request.input):
            if hasattr(item, "content") and isinstance(item.content, str):
                return item.content
            if hasattr(item, "role") and item.role == "user":
                return item.content if isinstance(item.content, str) else str(item.content)
        return str(request.input[-1])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Direct Optimized Module Invocation

# COMMAND ----------

print("=" * 80)
print("Direct Optimized Module Invocation")
print("=" * 80)

result = optimized_rag(question="How do you use Delta Live Tables?")
print(f"Reasoning: {result.reasoning}")
print(f"Answer: {result.answer}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ResponsesAgent Invocation with Optimized Module

# COMMAND ----------

optimized_agent = OptimizedDSPyResponsesAgent(optimized_rag)

print("=" * 80)
print("ResponsesAgent with Optimized Module")
print("=" * 80)

response = optimized_agent.predict(
    {
        "input": [
            {"role": "user", "content": "How do you use Delta Live Tables?"}
        ]
    }
)
print(response.model_dump(exclude_none=True))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC This notebook demonstrated the DSPy optimization workflow:
# MAGIC
# MAGIC 1. **Defined** a RAG module with `ChainOfThought` and vector search retrieval
# MAGIC 2. **Created** a training and evaluation dataset of Databricks questions
# MAGIC 3. **Evaluated** baseline performance with an LLM-as-judge metric
# MAGIC 4. **Optimized** prompts using `MIPROv2`
# MAGIC 5. **Compared** pre vs. post optimization scores
# MAGIC 6. **Saved/loaded** the optimized program for reuse
# MAGIC 7. **Wrapped** the optimized module in `ResponsesAgent` for deployment
