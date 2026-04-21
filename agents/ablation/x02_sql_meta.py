"""X02: SQL + metadata -- Same as X01 but with table metadata context.
Tests: does metadata improve SQL generation?"""
import os
from databricks_langchain import ChatDatabricks

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-6")
CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")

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

SQL_PROMPT = """Write a read-only SELECT query to answer this question.
Tables: {catalog}.{schema}.trials, .patients, .adverse_events, .lab_results, .site_performance, .protocol_amendments

{metadata}

Return ONLY the SQL, no explanation.

Question: {question}
SQL:"""


def invoke(question: str) -> dict:
    from agents.shared import execute_sql, query_table_metadata

    _token_accumulator[0] = 0
    metadata = query_table_metadata(question, k=4)
    meta_block = f"Schema context:\n{metadata}" if metadata else ""
    prompt = SQL_PROMPT.format(catalog=CATALOG, schema=SCHEMA, metadata=meta_block, question=question)
    resp = llm.invoke(prompt)
    sql = resp.content.strip().strip("```").strip("sql\n").strip()
    _rows, formatted = execute_sql(sql)
    answer_resp = llm.invoke(f"SQL result:\n{formatted}\n\nQuestion: {question}\nAnswer concisely:")
    token_count = _token_accumulator[0]
    if token_count == 0:
        token_count = (len(question) + len(formatted) + len(answer_resp.content)) // 4
    return {"answer": answer_resp.content, "sql": sql, "token_count": token_count}
