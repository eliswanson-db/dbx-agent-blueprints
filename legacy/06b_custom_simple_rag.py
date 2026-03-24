# Databricks notebook source
# MAGIC %md
# MAGIC # Custom Simple RAG Chain
# MAGIC
# MAGIC This notebook implements a simple RAG chain using only custom Python code (no framework):
# MAGIC
# MAGIC **Architecture:**
# MAGIC - Databricks Vector Search for retrieval via `VectorSearchClient`
# MAGIC - OpenAI-compatible Databricks endpoint for generation
# MAGIC - Pure Python retrieve-then-generate flow
# MAGIC
# MAGIC **Prediction Modes:**
# MAGIC - Direct function invocation
# MAGIC - ResponsesAgent wrapper for Databricks Model Serving
# MAGIC
# MAGIC ```mermaid
# MAGIC graph LR
# MAGIC     Q([User Query]) --> Retrieve[VectorSearchClient]
# MAGIC     Retrieve --> Prompt[Format Prompt with Context]
# MAGIC     Prompt --> LLM[Databricks LLM Endpoint]
# MAGIC     LLM --> A([Answer])
# MAGIC ```

# COMMAND ----------

# MAGIC %pip install -U -qqqq databricks-vectorsearch mlflow-skinny[databricks] databricks-agents databricks-sdk openai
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
# MAGIC ## Define the Custom RAG Agent

# COMMAND ----------

# MAGIC %%writefile agent_custom_rag.py
# MAGIC import mlflow
# MAGIC from typing import Generator
# MAGIC from openai import OpenAI
# MAGIC from databricks.sdk import WorkspaceClient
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
# MAGIC # Clients (auth via Databricks SDK unified auth)
# MAGIC ############################################
# MAGIC w = WorkspaceClient()
# MAGIC
# MAGIC vsc = VectorSearchClient(disable_notice=True)
# MAGIC vs_index = vsc.get_index(index_name=VECTOR_SEARCH_INDEX)
# MAGIC
# MAGIC llm_client = OpenAI(
# MAGIC     api_key=w.config.token,
# MAGIC     base_url=f"{w.config.host}/serving-endpoints",
# MAGIC )
# MAGIC
# MAGIC SYSTEM_PROMPT = """You are a helpful assistant that answers questions about Databricks.
# MAGIC Use the provided context to answer the question accurately and concisely.
# MAGIC If the context doesn't contain enough information, say so clearly."""
# MAGIC
# MAGIC ############################################
# MAGIC # RAG Chain
# MAGIC ############################################
# MAGIC def retrieve_context(query: str, num_results: int = NUM_RESULTS) -> list[str]:
# MAGIC     results = vs_index.similarity_search(
# MAGIC         query_text=query,
# MAGIC         columns=[TEXT_COLUMN],
# MAGIC         num_results=num_results,
# MAGIC     )
# MAGIC     return [row[0] for row in results["result"]["data_array"]]
# MAGIC
# MAGIC def generate_answer(question: str, context_docs: list[str]) -> str:
# MAGIC     context = "\n\n---\n\n".join(context_docs)
# MAGIC     response = llm_client.chat.completions.create(
# MAGIC         model=LLM_ENDPOINT_NAME,
# MAGIC         messages=[
# MAGIC             {"role": "system", "content": SYSTEM_PROMPT},
# MAGIC             {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
# MAGIC         ],
# MAGIC         max_tokens=1024,
# MAGIC         temperature=0.1,
# MAGIC     )
# MAGIC     return response.choices[0].message.content
# MAGIC
# MAGIC def rag_chain(question: str) -> str:
# MAGIC     docs = retrieve_context(question)
# MAGIC     return generate_answer(question, docs)
# MAGIC
# MAGIC ############################################
# MAGIC # ResponsesAgent Wrapper
# MAGIC ############################################
# MAGIC class CustomRAGResponsesAgent(ResponsesAgent):
# MAGIC     def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
# MAGIC         question = self._extract_question(request)
# MAGIC         answer = rag_chain(question)
# MAGIC         return ResponsesAgentResponse(
# MAGIC             output=[self.create_text_output_item(text=answer, id="msg_001")]
# MAGIC         )
# MAGIC
# MAGIC     def predict_stream(
# MAGIC         self, request: ResponsesAgentRequest
# MAGIC     ) -> Generator[ResponsesAgentStreamEvent, None, None]:
# MAGIC         question = self._extract_question(request)
# MAGIC         docs = retrieve_context(question)
# MAGIC         context = "\n\n---\n\n".join(docs)
# MAGIC         stream = llm_client.chat.completions.create(
# MAGIC             model=LLM_ENDPOINT_NAME,
# MAGIC             messages=[
# MAGIC                 {"role": "system", "content": SYSTEM_PROMPT},
# MAGIC                 {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
# MAGIC             ],
# MAGIC             max_tokens=1024,
# MAGIC             temperature=0.1,
# MAGIC             stream=True,
# MAGIC         )
# MAGIC         for chunk in stream:
# MAGIC             if chunk.choices and chunk.choices[0].delta.content:
# MAGIC                 yield ResponsesAgentStreamEvent(
# MAGIC                     **self.create_text_delta(
# MAGIC                         delta=chunk.choices[0].delta.content,
# MAGIC                         item_id="resp_001",
# MAGIC                     )
# MAGIC                 )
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
# MAGIC AGENT = CustomRAGResponsesAgent()
# MAGIC mlflow.models.set_model(AGENT)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test the Agent

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Direct Invocation (without ResponsesAgent)

# COMMAND ----------

from agent_custom_rag import rag_chain

print("=" * 80)
print("Direct Custom RAG Invocation")
print("=" * 80)

answer = rag_chain("What is Delta Lake?")
print(f"Answer: {answer}")

# COMMAND ----------

answer2 = rag_chain("How does Unity Catalog work?")
print(f"Answer: {answer2}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ResponsesAgent Invocation

# COMMAND ----------

from agent_custom_rag import AGENT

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
from agent_custom_rag import VECTOR_SEARCH_INDEX, LLM_ENDPOINT_NAME

resources = [
    DatabricksVectorSearchIndex(index_name=VECTOR_SEARCH_INDEX),
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT_NAME),
]

with mlflow.start_run():
    logged_agent_info = mlflow.pyfunc.log_model(
        name="agent",
        python_model="agent_custom_rag.py",
        pip_requirements=[
            "databricks-vectorsearch",
            "databricks-sdk",
            "openai",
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
