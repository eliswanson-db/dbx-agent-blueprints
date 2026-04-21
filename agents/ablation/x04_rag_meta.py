"""X04: RAG + metadata -- Same as X03 but with table metadata context.
Tests: does metadata help narrative-only RAG?"""
import os
import textwrap
from databricks_langchain import ChatDatabricks
from databricks.vector_search.client import VectorSearchClient
from langchain_core.messages import HumanMessage, SystemMessage

CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-6")
VS_INDEX = f"{CATALOG}.{SCHEMA}.vs_protocols_dense"

SYSTEM_PROMPT = textwrap.dedent("""\
    You are a clinical trial data analyst. Answer questions using ONLY the provided context.
    If the context is insufficient, say so. Cite specific data points when possible.""")


def invoke(question: str) -> dict:
    from agents.shared import query_table_metadata

    vsc = VectorSearchClient(disable_notice=True)
    idx = vsc.get_index(index_name=VS_INDEX)
    resp = idx.similarity_search(
        query_text=question, columns=["trial_id", "amendment_type", "rationale_text"], num_results=5
    )
    rows = resp.get("result", {}).get("data_array", [])
    chunks = [f"[{r[0]}] ({r[1]}): {r[2]}" for r in rows]

    metadata_ctx = query_table_metadata(question, k=3)
    context_parts = []
    if metadata_ctx:
        context_parts.append(f"=== Data Dictionary ===\n{metadata_ctx}")
    context_parts.append("=== Retrieved Documents ===\n" + "\n\n---\n\n".join(chunks))
    context = "\n\n".join(context_parts)

    user_msg = f"Context:\n{context}\n\nQuestion:\n{question}"
    llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_msg)])
    answer = getattr(resp, "content", None) or str(resp)
    meta = getattr(resp, "response_metadata", {}) or {}
    usage = meta.get("token_usage") or meta.get("usage") or {}
    tokens = int(usage.get("total_tokens") or usage.get("total_token_count") or 0)
    return {"answer": answer, "token_count": tokens}
