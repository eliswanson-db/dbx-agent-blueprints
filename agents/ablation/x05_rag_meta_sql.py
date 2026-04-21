"""X05: RAG + metadata + SQL fallback -- RAG with metadata-guided SQL when needed.
Tests: does giving RAG the ability to execute SQL close the gap with SQL-native approaches?"""
import os
import textwrap
from databricks_langchain import ChatDatabricks
from databricks.vector_search.client import VectorSearchClient
from langchain_core.messages import HumanMessage, SystemMessage

CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-6")
VS_INDEX = f"{CATALOG}.{SCHEMA}.vs_protocols_dense"

_base_llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
_token_accumulator = [0]


class _TokenTrackingLLM:
    def __init__(self, base):
        self._base = base

    def invoke(self, *args, **kwargs):
        resp = self._base.invoke(*args, **kwargs)
        meta = getattr(resp, "response_metadata", {}) or {}
        usage = meta.get("token_usage") or meta.get("usage") or {}
        _token_accumulator[0] += int(usage.get("total_tokens") or usage.get("total_token_count") or 0)
        return resp

    def __getattr__(self, name):
        return getattr(self._base, name)


llm = _TokenTrackingLLM(_base_llm)

SYSTEM_PROMPT = textwrap.dedent("""\
    You are a clinical trial data analyst. Answer questions using the provided context.
    If the context is insufficient for a precise answer, say so.
    Cite specific data points when possible.""")

NEEDS_SQL_PROMPT = """Given the question and available context, does the answer require precise numbers, counts, or aggregations from the database? Answer YES or NO.

Question: {question}
Available context type: protocol amendment narratives + table metadata
Answer (YES/NO):"""


def invoke(question: str) -> dict:
    from agents.shared import execute_sql, query_table_metadata

    _token_accumulator[0] = 0
    metadata_ctx = query_table_metadata(question, k=4)

    # Check if we need SQL
    needs_sql_resp = llm.invoke(NEEDS_SQL_PROMPT.format(question=question))
    needs_sql = "YES" in needs_sql_resp.content.upper()

    context_parts = []
    sql_result = None

    if metadata_ctx:
        context_parts.append(f"=== Data Dictionary ===\n{metadata_ctx}")

    if needs_sql:
        sql_prompt = (
            f"Write a read-only SELECT for: {question}\n"
            f"Tables: {CATALOG}.{SCHEMA}.trials, .patients, .adverse_events, .lab_results, .site_performance, .protocol_amendments\n"
        )
        if metadata_ctx:
            sql_prompt += f"\n{metadata_ctx}\n"
        sql_prompt += "\nReturn ONLY the SQL:"
        sql_resp = llm.invoke(sql_prompt)
        sql = sql_resp.content.strip().strip("```").strip("sql\n").strip()
        _rows, formatted = execute_sql(sql)
        context_parts.append(f"=== SQL Result ===\nQuery: {sql}\n{formatted}")
        sql_result = sql

    # Always include RAG
    vsc = VectorSearchClient(disable_notice=True)
    idx = vsc.get_index(index_name=VS_INDEX)
    vs_resp = idx.similarity_search(
        query_text=question, columns=["trial_id", "amendment_type", "rationale_text"], num_results=5
    )
    rows = vs_resp.get("result", {}).get("data_array", [])
    chunks = [f"[{r[0]}] ({r[1]}): {r[2]}" for r in rows]
    context_parts.append("=== Protocol Documents ===\n" + "\n\n---\n\n".join(chunks))

    context = "\n\n".join(context_parts)
    user_msg = f"Context:\n{context}\n\nQuestion:\n{question}"
    answer_resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_msg)])
    answer = getattr(answer_resp, "content", None) or str(answer_resp)

    token_count = _token_accumulator[0]
    if token_count == 0:
        total_text = len(question) + len(context) + len(answer)
        token_count = total_text // 4
    return {"answer": answer, "sql": sql_result, "needs_sql": needs_sql, "token_count": token_count}
