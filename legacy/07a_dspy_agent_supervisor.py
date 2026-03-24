# Databricks notebook source
# MAGIC %md
# MAGIC # DSPy Agent Supervisor with Retrieval Subagent
# MAGIC
# MAGIC This notebook implements a supervisor agent using DSPy's `ReAct` module:
# MAGIC
# MAGIC **Architecture:**
# MAGIC - **Supervisor**: `dspy.ReAct` agent that decides when to retrieve and when to answer
# MAGIC - **Retrieval Tool**: Queries Databricks Vector Search index
# MAGIC - **Summarization Tool**: Condenses long retrieved passages
# MAGIC - Supervisor orchestrates tool use over multiple iterations
# MAGIC
# MAGIC **Prediction Modes:**
# MAGIC - Direct DSPy module invocation
# MAGIC - ResponsesAgent wrapper for Databricks Model Serving
# MAGIC
# MAGIC ```mermaid
# MAGIC graph TD
# MAGIC     Q([User Query]) --> Supervisor[DSPy ReAct Supervisor]
# MAGIC     Supervisor -->|"search_databricks_docs"| Retrieval[Vector Search Subagent]
# MAGIC     Retrieval --> VS[(Vector Index)]
# MAGIC     VS --> Retrieval
# MAGIC     Retrieval --> Supervisor
# MAGIC     Supervisor -->|"summarize_passages"| Summarizer[Summarization Tool]
# MAGIC     Summarizer --> Supervisor
# MAGIC     Supervisor -->|finish| A([Final Answer])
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
# MAGIC ## Define the DSPy Supervisor Agent

# COMMAND ----------

# MAGIC %%writefile agent_dspy_supervisor.py
# MAGIC import dspy
# MAGIC import mlflow
# MAGIC from typing import Generator
# MAGIC from databricks.vector_search.client import VectorSearchClient
# MAGIC from mlflow.pyfunc import ResponsesAgent
# MAGIC from mlflow.types.responses import (
# MAGIC     ResponsesAgentRequest,
# MAGIC     ResponsesAgentResponse,
# MAGIC     ResponsesAgentStreamEvent,
# MAGIC )
# MAGIC
# MAGIC ############################################
# MAGIC # Configuration
# MAGIC ############################################
# MAGIC VECTOR_SEARCH_INDEX = "eswanson.rag_chatbot.databricks_docs_course_example"
# MAGIC LLM_ENDPOINT_NAME = "databricks-claude-sonnet-4-5"
# MAGIC TEXT_COLUMN = "content"
# MAGIC NUM_RESULTS = 5
# MAGIC
# MAGIC ############################################
# MAGIC # DSPy LM Setup
# MAGIC ############################################
# MAGIC lm = dspy.LM(f"databricks/{LLM_ENDPOINT_NAME}", temperature=0.1, max_tokens=2048)
# MAGIC dspy.configure(lm=lm)
# MAGIC
# MAGIC ############################################
# MAGIC # Vector Search Client
# MAGIC ############################################
# MAGIC vsc = VectorSearchClient(disable_notice=True)
# MAGIC vs_index = vsc.get_index(index_name=VECTOR_SEARCH_INDEX)
# MAGIC
# MAGIC ############################################
# MAGIC # Tools for the Supervisor
# MAGIC ############################################
# MAGIC def search_databricks_docs(query: str) -> list[str]:
# MAGIC     """Search the Databricks documentation vector index for passages relevant to the query.
# MAGIC     Returns the top matching passages."""
# MAGIC     results = vs_index.similarity_search(
# MAGIC         query_text=query,
# MAGIC         columns=[TEXT_COLUMN],
# MAGIC         num_results=NUM_RESULTS,
# MAGIC     )
# MAGIC     docs = [row[0] for row in results["result"]["data_array"]]
# MAGIC     return docs
# MAGIC
# MAGIC def summarize_passages(passages_text: str) -> str:
# MAGIC     """Summarize a set of retrieved passages into a concise summary.
# MAGIC     Use this when you have multiple long passages and need a shorter synthesis."""
# MAGIC     summarizer = dspy.ChainOfThought("text -> summary")
# MAGIC     result = summarizer(text=passages_text)
# MAGIC     return result.summary
# MAGIC
# MAGIC ############################################
# MAGIC # DSPy ReAct Supervisor
# MAGIC ############################################
# MAGIC instructions = (
# MAGIC     "You are a Databricks documentation expert. "
# MAGIC     "Use search_databricks_docs to find relevant information, "
# MAGIC     "and summarize_passages if the results are too verbose. "
# MAGIC     "Provide a clear, accurate answer based on retrieved context."
# MAGIC )
# MAGIC
# MAGIC supervisor_signature = dspy.Signature("question -> answer", instructions)
# MAGIC supervisor_module = dspy.ReAct(
# MAGIC     supervisor_signature,
# MAGIC     tools=[search_databricks_docs, summarize_passages],
# MAGIC     max_iters=6,
# MAGIC )
# MAGIC
# MAGIC ############################################
# MAGIC # ResponsesAgent Wrapper
# MAGIC ############################################
# MAGIC class DSPySupervisorResponsesAgent(ResponsesAgent):
# MAGIC     def __init__(self):
# MAGIC         self.supervisor = dspy.ReAct(
# MAGIC             supervisor_signature,
# MAGIC             tools=[search_databricks_docs, summarize_passages],
# MAGIC             max_iters=6,
# MAGIC         )
# MAGIC
# MAGIC     def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
# MAGIC         question = self._extract_question(request)
# MAGIC         result = self.supervisor(question=question)
# MAGIC         return ResponsesAgentResponse(
# MAGIC             output=[self.create_text_output_item(text=result.answer, id="msg_001")]
# MAGIC         )
# MAGIC
# MAGIC     def predict_stream(
# MAGIC         self, request: ResponsesAgentRequest
# MAGIC     ) -> Generator[ResponsesAgentStreamEvent, None, None]:
# MAGIC         question = self._extract_question(request)
# MAGIC         result = self.supervisor(question=question)
# MAGIC         yield ResponsesAgentStreamEvent(
# MAGIC             **self.create_text_delta(delta=result.answer, item_id="resp_001")
# MAGIC         )
# MAGIC
# MAGIC     @staticmethod
# MAGIC     def _extract_question(request: ResponsesAgentRequest) -> str:
# MAGIC         for item in reversed(request.input):
# MAGIC             if hasattr(item, "content") and isinstance(item.content, str):
# MAGIC                 return item.content
# MAGIC             if hasattr(item, "role") and item.role == "user":
# MAGIC                 return item.content if isinstance(item.content, str) else str(item.content)
# MAGIC         return str(request.input[-1])
# MAGIC
# MAGIC ############################################
# MAGIC # Initialize
# MAGIC ############################################
# MAGIC mlflow.dspy.autolog()
# MAGIC AGENT = DSPySupervisorResponsesAgent()
# MAGIC mlflow.models.set_model(AGENT)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test the Agent

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Direct DSPy Invocation (without ResponsesAgent)

# COMMAND ----------

import dspy

LLM_ENDPOINT_NAME = "databricks-claude-sonnet-4-5"
lm = dspy.LM(f"databricks/{LLM_ENDPOINT_NAME}", temperature=0.1, max_tokens=2048)
dspy.configure(lm=lm)

from agent_dspy_supervisor import supervisor_module

print("=" * 80)
print("Direct DSPy Supervisor Invocation")
print("=" * 80)

result = supervisor_module(question="What is Delta Lake and how does it relate to Apache Spark?")
print(f"Answer: {result.answer}")
print(f"Trajectory: {result.trajectory}")

# COMMAND ----------

result2 = supervisor_module(question="How do you set up a Databricks SQL warehouse?")
print(f"Answer: {result2.answer}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ResponsesAgent Invocation

# COMMAND ----------

from agent_dspy_supervisor import AGENT

print("=" * 80)
print("ResponsesAgent Invocation")
print("=" * 80)

response = AGENT.predict(
    {
        "input": [
            {"role": "user", "content": "What is Delta Lake and how does it relate to Apache Spark?"}
        ]
    }
)
print(response.model_dump(exclude_none=True))

# COMMAND ----------

response2 = AGENT.predict(
    {
        "input": [
            {"role": "user", "content": "Explain Databricks Workflows and how to schedule jobs."}
        ]
    }
)
print(response2.model_dump(exclude_none=True))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log the Agent as an MLflow Model

# COMMAND ----------

import mlflow
from mlflow.models.resources import DatabricksVectorSearchIndex, DatabricksServingEndpoint
from pkg_resources import get_distribution
from agent_dspy_supervisor import VECTOR_SEARCH_INDEX, LLM_ENDPOINT_NAME

resources = [
    DatabricksVectorSearchIndex(index_name=VECTOR_SEARCH_INDEX),
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT_NAME),
]

with mlflow.start_run():
    logged_agent_info = mlflow.pyfunc.log_model(
        name="agent",
        python_model="agent_dspy_supervisor.py",
        pip_requirements=[
            f"dspy=={get_distribution('dspy').version}",
            "databricks-vectorsearch",
            f"mlflow=={get_distribution('mlflow').version}",
        ],
        resources=resources,
    )

print(f"Agent logged: {logged_agent_info.model_uri}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pre-deployment Validation

# COMMAND ----------

mlflow.models.predict(
    model_uri=f"runs:/{logged_agent_info.run_id}/agent",
    input_data={
        "input": [
            {"role": "user", "content": "What are Databricks notebooks and how do they work?"}
        ]
    },
    env_manager="uv",
)
