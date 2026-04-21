"""X07: Genie + metadata -- Genie with metadata-informed question rewriting.
Tests: does metadata context improve Genie's NL-to-SQL accuracy?"""
import os
from databricks_langchain import ChatDatabricks

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-6")

_base_llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=512)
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

REWRITE_PROMPT = """Rewrite this question to be more precise for a SQL engine, using the schema context below.
Use exact column names, table names, and value literals where possible.
Return ONLY the rewritten question.

Schema context:
{metadata}

Original question: {question}
Rewritten question:"""


def invoke(question: str) -> dict:
    from agents.shared import query_genie, query_table_metadata

    _token_accumulator[0] = 0
    metadata = query_table_metadata(question, k=3)
    if metadata:
        rewrite_resp = llm.invoke(REWRITE_PROMPT.format(metadata=metadata, question=question))
        refined_question = rewrite_resp.content.strip()
    else:
        refined_question = question

    result = query_genie(refined_question)
    answer = result["answer"]
    token_count = _token_accumulator[0] + (len(question) + len(answer)) // 4
    return {
        "answer": answer,
        "original_question": question,
        "refined_question": refined_question,
        "sql_generated": result.get("sql"),
        "token_count": token_count,
    }
