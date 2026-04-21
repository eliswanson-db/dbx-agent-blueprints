"""A-04: Simple Router Agent -- Classify question type, route to handler.

Minimal architecture: no loop, no replanning. Fast and cheap.
Routes to Genie (structured), RAG (unstructured), or both (hybrid).
"""
import os
from databricks_langchain import ChatDatabricks
from databricks.vector_search.client import VectorSearchClient

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-6")
CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
VS_INDEX = f"{CATALOG}.{SCHEMA}.vs_protocols_dense"

_base_llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
vsc = VectorSearchClient(disable_notice=True)
_token_accumulator = [0]


def _extract_tokens(resp) -> int:
    meta = getattr(resp, "response_metadata", {}) or {}
    usage = meta.get("token_usage") or meta.get("usage") or {}
    return int(usage.get("total_tokens") or usage.get("total_token_count") or 0)


class _TokenTrackingLLM:
    def __init__(self, base):
        self._base = base

    def invoke(self, *args, **kwargs):
        resp = self._base.invoke(*args, **kwargs)
        _token_accumulator[0] += _extract_tokens(resp)
        return resp

    def __getattr__(self, name):
        return getattr(self._base, name)


llm = _TokenTrackingLLM(_base_llm)

CLASSIFY_PROMPT = """Classify this question into exactly one category:
- "structured": needs counts, aggregates, specific trial data from tables
- "unstructured": needs protocol text, rationale, inclusion criteria narrative
- "hybrid": needs both structured data and narrative context

Question: {question}
Category (one word):"""


def classify(question: str) -> str:
    resp = llm.invoke(CLASSIFY_PROMPT.format(question=question))
    cat = resp.content.strip().lower().split()[0].strip("'\"")
    return cat if cat in ("structured", "unstructured", "hybrid") else "hybrid"


def rag_answer(question: str) -> dict:
    from agents.shared import query_table_metadata

    idx = vsc.get_index(index_name=VS_INDEX)
    resp = idx.similarity_search(query_text=question, columns=["rationale_text"], num_results=5)
    chunks = [row[0] for row in resp.get("result", {}).get("data_array", [])]
    metadata_ctx = query_table_metadata(question, k=3)
    context_parts = []
    if metadata_ctx:
        context_parts.append(f"Data Dictionary:\n{metadata_ctx}")
    context_parts.append("\n\n---\n\n".join(chunks))
    context = "\n\n".join(context_parts)
    answer_resp = llm.invoke(f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")
    return {"answer": answer_resp.content, "retrieved_context": chunks}


def genie_answer(question: str) -> dict:
    from agents.shared import query_genie
    return query_genie(question)


def invoke(question: str) -> dict:
    _token_accumulator[0] = 0
    route = classify(question)
    if route == "structured":
        genie_out = genie_answer(question)
        answer = genie_out["answer"]
        token_count = _token_accumulator[0] or (len(question) + len(answer)) // 4
        return {"answer": answer, "route": route, "sql_generated": genie_out.get("sql"), "token_count": token_count}
    elif route == "unstructured":
        rag_out = rag_answer(question)
        answer = rag_out["answer"]
        token_count = _token_accumulator[0]
        if token_count == 0:
            ctx_len = sum(len(c) for c in rag_out.get("retrieved_context", []))
            token_count = (len(question) + ctx_len + len(answer)) // 4
        return {"answer": answer, "route": route, "retrieved_context": rag_out["retrieved_context"], "token_count": token_count}
    else:
        rag_out = rag_answer(question)
        genie_out = genie_answer(question)
        merge = llm.invoke(
            f"Structured data:\n{genie_out['answer']}\n\n"
            f"Narrative context:\n{rag_out['answer']}\n\n"
            f"Question: {question}\nSynthesized answer:"
        )
        token_count = _token_accumulator[0]
        if token_count == 0:
            ctx_len = sum(len(c) for c in rag_out.get("retrieved_context", []))
            token_count = (len(question) + len(genie_out["answer"]) + ctx_len + len(merge.content)) // 4
        return {"answer": merge.content, "route": route, "retrieved_context": rag_out["retrieved_context"], "token_count": token_count}
