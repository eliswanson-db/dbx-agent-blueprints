# Databricks notebook source
# MAGIC %md
# MAGIC # DSPy Simple RAG Chain
# MAGIC
# MAGIC This notebook implements a simple RAG chain using DSPy:
# MAGIC
# MAGIC **Architecture:**
# MAGIC - DSPy `ChainOfThought` module for generation
# MAGIC - Databricks Vector Search for retrieval
# MAGIC - Single retrieve-then-generate flow
# MAGIC
# MAGIC **Prediction Modes:**
# MAGIC - Direct DSPy module invocation
# MAGIC - ResponsesAgent wrapper for Databricks Model Serving
# MAGIC
# MAGIC ```mermaid
# MAGIC graph LR
# MAGIC     Q([User Query]) --> Retrieve[Vector Search Retrieval]
# MAGIC     Retrieve --> Generate[DSPy ChainOfThought]
# MAGIC     Generate --> A([Answer])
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
# MAGIC ## Define the DSPy RAG Agent
# MAGIC
# MAGIC We write the agent code to a file so it can be logged with MLflow's models-from-code pattern.

# COMMAND ----------

# MAGIC %%writefile agent_dspy_rag.py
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
# MAGIC lm = dspy.LM(f"databricks/{LLM_ENDPOINT_NAME}", temperature=0.1, max_tokens=1024)
# MAGIC dspy.configure(lm=lm)
# MAGIC
# MAGIC ############################################
# MAGIC # Vector Search Retrieval
# MAGIC ############################################
# MAGIC vsc = VectorSearchClient(disable_notice=True)
# MAGIC vs_index = vsc.get_index(index_name=VECTOR_SEARCH_INDEX)
# MAGIC
# MAGIC def retrieve_context(query: str, num_results: int = NUM_RESULTS) -> str:
# MAGIC     results = vs_index.similarity_search(
# MAGIC         query_text=query,
# MAGIC         columns=[TEXT_COLUMN],
# MAGIC         num_results=num_results,
# MAGIC     )
# MAGIC     docs = [row[0] for row in results["result"]["data_array"]]
# MAGIC     return "\n\n---\n\n".join(docs)
# MAGIC
# MAGIC ############################################
# MAGIC # DSPy RAG Module
# MAGIC ############################################
# MAGIC class RAG(dspy.Module):
# MAGIC     def __init__(self):
# MAGIC         self.generate = dspy.ChainOfThought("context, question -> answer")
# MAGIC
# MAGIC     def forward(self, question: str) -> dspy.Prediction:
# MAGIC         context = retrieve_context(question)
# MAGIC         return self.generate(context=context, question=question)
# MAGIC
# MAGIC rag_module = RAG()
# MAGIC
# MAGIC ############################################
# MAGIC # ResponsesAgent Wrapper
# MAGIC ############################################
# MAGIC class DSPyResponsesAgent(ResponsesAgent):
# MAGIC     def __init__(self):
# MAGIC         self.rag = RAG()
# MAGIC
# MAGIC     def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
# MAGIC         question = self._extract_question(request)
# MAGIC         result = self.rag(question=question)
# MAGIC         return ResponsesAgentResponse(
# MAGIC             output=[self.create_text_output_item(text=result.answer, id="msg_001")]
# MAGIC         )
# MAGIC
# MAGIC     def predict_stream(
# MAGIC         self, request: ResponsesAgentRequest
# MAGIC     ) -> Generator[ResponsesAgentStreamEvent, None, None]:
# MAGIC         question = self._extract_question(request)
# MAGIC         result = self.rag(question=question)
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
# MAGIC AGENT = DSPyResponsesAgent()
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

VECTOR_SEARCH_INDEX = "eswanson.rag_chatbot.databricks_docs_course_example"
LLM_ENDPOINT_NAME = "databricks-claude-sonnet-4-5"
TEXT_COLUMN = "content"
NUM_RESULTS = 5

lm = dspy.LM(f"databricks/{LLM_ENDPOINT_NAME}", temperature=0.1, max_tokens=1024)
dspy.configure(lm=lm)

from agent_dspy_rag import rag_module

print("=" * 80)
print("Direct DSPy Invocation")
print("=" * 80)

result = rag_module(question="What is Delta Lake?")
print(f"Reasoning: {result.reasoning}")
print(f"Answer: {result.answer}")

# COMMAND ----------

result2 = rag_module(question="How does Unity Catalog work?")
print(f"Reasoning: {result2.reasoning}")
print(f"Answer: {result2.answer}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ResponsesAgent Invocation

# COMMAND ----------

from agent_dspy_rag import AGENT

print("=" * 80)
print("ResponsesAgent Invocation")
print("=" * 80)

response = AGENT.predict(
    {
        "input": [
            {"role": "user", "content": "What is Delta Lake?"}
        ]
    }
)
print(response.model_dump(exclude_none=True))

# COMMAND ----------

response2 = AGENT.predict(
    {
        "input": [
            {"role": "user", "content": "How do you create a cluster in Databricks?"}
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

resources = [
    DatabricksVectorSearchIndex(index_name=VECTOR_SEARCH_INDEX),
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT_NAME),
]

with mlflow.start_run():
    logged_agent_info = mlflow.pyfunc.log_model(
        name="agent",
        python_model="agent_dspy_rag.py",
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
            {"role": "user", "content": "What is a Databricks workspace?"}
        ]
    },
    env_manager="uv",
)
