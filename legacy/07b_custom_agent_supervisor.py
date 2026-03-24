# Databricks notebook source
# MAGIC %md
# MAGIC # Custom Agent Supervisor with Retrieval Subagent
# MAGIC
# MAGIC This notebook implements a supervisor agent using pure Python with function-calling:
# MAGIC
# MAGIC **Architecture:**
# MAGIC - **Supervisor**: Custom agentic loop using OpenAI-compatible function calling
# MAGIC - **Retrieval Subagent**: Queries Databricks Vector Search index
# MAGIC - **Summarization Tool**: Condenses long passages
# MAGIC - Supervisor loops: call LLM -> parse tool calls -> execute tools -> repeat until done
# MAGIC
# MAGIC **Prediction Modes:**
# MAGIC - Direct function invocation
# MAGIC - ResponsesAgent wrapper for Databricks Model Serving
# MAGIC
# MAGIC ```mermaid
# MAGIC graph TD
# MAGIC     Q([User Query]) --> Supervisor[Supervisor Loop]
# MAGIC     Supervisor -->|function call| Router{Tool Router}
# MAGIC     Router -->|"search_databricks_docs"| Retrieval[Vector Search Subagent]
# MAGIC     Retrieval --> VS[(Vector Index)]
# MAGIC     VS --> Retrieval
# MAGIC     Router -->|"summarize_text"| Summarizer[Summarization via LLM]
# MAGIC     Retrieval --> Supervisor
# MAGIC     Summarizer --> Supervisor
# MAGIC     Supervisor -->|no tool calls| A([Final Answer])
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
# MAGIC ## Define the Custom Supervisor Agent

# COMMAND ----------

# MAGIC %%writefile agent_custom_supervisor.py
# MAGIC import json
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
# MAGIC MAX_ITERATIONS = 6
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
# MAGIC ############################################
# MAGIC # Tool Definitions (OpenAI function calling schema)
# MAGIC ############################################
# MAGIC TOOLS = [
# MAGIC     {
# MAGIC         "type": "function",
# MAGIC         "function": {
# MAGIC             "name": "search_databricks_docs",
# MAGIC             "description": "Search the Databricks documentation vector index for passages relevant to the query.",
# MAGIC             "parameters": {
# MAGIC                 "type": "object",
# MAGIC                 "properties": {
# MAGIC                     "query": {"type": "string", "description": "Search query for Databricks docs"}
# MAGIC                 },
# MAGIC                 "required": ["query"],
# MAGIC             },
# MAGIC         },
# MAGIC     },
# MAGIC     {
# MAGIC         "type": "function",
# MAGIC         "function": {
# MAGIC             "name": "summarize_text",
# MAGIC             "description": "Summarize a long text into a concise summary. Use when retrieved passages are too verbose.",
# MAGIC             "parameters": {
# MAGIC                 "type": "object",
# MAGIC                 "properties": {
# MAGIC                     "text": {"type": "string", "description": "Text to summarize"}
# MAGIC                 },
# MAGIC                 "required": ["text"],
# MAGIC             },
# MAGIC         },
# MAGIC     },
# MAGIC ]
# MAGIC
# MAGIC SYSTEM_PROMPT = """You are a Databricks documentation expert supervisor agent.
# MAGIC You have access to tools to search Databricks docs and summarize text.
# MAGIC Use these tools to find accurate information and provide clear answers.
# MAGIC Always search for relevant docs before answering questions about Databricks."""
# MAGIC
# MAGIC ############################################
# MAGIC # Tool Implementations
# MAGIC ############################################
# MAGIC def search_databricks_docs(query: str) -> str:
# MAGIC     results = vs_index.similarity_search(
# MAGIC         query_text=query,
# MAGIC         columns=[TEXT_COLUMN],
# MAGIC         num_results=NUM_RESULTS,
# MAGIC     )
# MAGIC     docs = [row[0] for row in results["result"]["data_array"]]
# MAGIC     return "\n\n---\n\n".join(docs)
# MAGIC
# MAGIC def summarize_text(text: str) -> str:
# MAGIC     response = llm_client.chat.completions.create(
# MAGIC         model=LLM_ENDPOINT_NAME,
# MAGIC         messages=[
# MAGIC             {"role": "system", "content": "Summarize the following text concisely."},
# MAGIC             {"role": "user", "content": text},
# MAGIC         ],
# MAGIC         max_tokens=512,
# MAGIC         temperature=0.1,
# MAGIC     )
# MAGIC     return response.choices[0].message.content
# MAGIC
# MAGIC TOOL_DISPATCH = {
# MAGIC     "search_databricks_docs": search_databricks_docs,
# MAGIC     "summarize_text": summarize_text,
# MAGIC }
# MAGIC
# MAGIC ############################################
# MAGIC # Supervisor Agent Loop
# MAGIC ############################################
# MAGIC def supervisor_agent(question: str) -> str:
# MAGIC     messages = [
# MAGIC         {"role": "system", "content": SYSTEM_PROMPT},
# MAGIC         {"role": "user", "content": question},
# MAGIC     ]
# MAGIC
# MAGIC     for _ in range(MAX_ITERATIONS):
# MAGIC         response = llm_client.chat.completions.create(
# MAGIC             model=LLM_ENDPOINT_NAME,
# MAGIC             messages=messages,
# MAGIC             tools=TOOLS,
# MAGIC             temperature=0.1,
# MAGIC             max_tokens=2048,
# MAGIC         )
# MAGIC         assistant_msg = response.choices[0].message
# MAGIC         messages.append(assistant_msg)
# MAGIC
# MAGIC         if not assistant_msg.tool_calls:
# MAGIC             return assistant_msg.content
# MAGIC
# MAGIC         for tool_call in assistant_msg.tool_calls:
# MAGIC             fn_name = tool_call.function.name
# MAGIC             fn_args = json.loads(tool_call.function.arguments)
# MAGIC             result = TOOL_DISPATCH[fn_name](**fn_args)
# MAGIC             messages.append({
# MAGIC                 "role": "tool",
# MAGIC                 "tool_call_id": tool_call.id,
# MAGIC                 "content": result,
# MAGIC             })
# MAGIC
# MAGIC     return messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content
# MAGIC
# MAGIC ############################################
# MAGIC # ResponsesAgent Wrapper
# MAGIC ############################################
# MAGIC class CustomSupervisorResponsesAgent(ResponsesAgent):
# MAGIC     def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
# MAGIC         question = self._extract_question(request)
# MAGIC         answer = supervisor_agent(question)
# MAGIC         return ResponsesAgentResponse(
# MAGIC             output=[self.create_text_output_item(text=answer, id="msg_001")]
# MAGIC         )
# MAGIC
# MAGIC     def predict_stream(
# MAGIC         self, request: ResponsesAgentRequest
# MAGIC     ) -> Generator[ResponsesAgentStreamEvent, None, None]:
# MAGIC         question = self._extract_question(request)
# MAGIC         answer = supervisor_agent(question)
# MAGIC         yield ResponsesAgentStreamEvent(
# MAGIC             **self.create_text_delta(delta=answer, item_id="resp_001")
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
# MAGIC AGENT = CustomSupervisorResponsesAgent()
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

from agent_custom_supervisor import supervisor_agent

print("=" * 80)
print("Direct Custom Supervisor Invocation")
print("=" * 80)

answer = supervisor_agent("What is Delta Lake and how does it handle ACID transactions?")
print(f"Answer: {answer}")

# COMMAND ----------

answer2 = supervisor_agent("How do Databricks Workflows differ from traditional cron jobs?")
print(f"Answer: {answer2}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### ResponsesAgent Invocation

# COMMAND ----------

from agent_custom_supervisor import AGENT

print("=" * 80)
print("ResponsesAgent Invocation")
print("=" * 80)

response = AGENT.predict(
    {
        "input": [
            {"role": "user", "content": "What is Delta Lake and how does it handle ACID transactions?"}
        ]
    }
)
print(response.model_dump(exclude_none=True))

# COMMAND ----------

response2 = AGENT.predict(
    {
        "input": [
            {"role": "user", "content": "Explain how to use MLflow on Databricks for experiment tracking."}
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
from agent_custom_supervisor import VECTOR_SEARCH_INDEX, LLM_ENDPOINT_NAME

resources = [
    DatabricksVectorSearchIndex(index_name=VECTOR_SEARCH_INDEX),
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT_NAME),
]

with mlflow.start_run():
    logged_agent_info = mlflow.pyfunc.log_model(
        name="agent",
        python_model="agent_custom_supervisor.py",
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
            {"role": "user", "content": "What are Databricks notebooks and how do they work?"}
        ]
    },
    env_manager="uv",
)
