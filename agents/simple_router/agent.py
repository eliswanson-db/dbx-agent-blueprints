"""A-04: Simple Router Agent -- Classify question type, route to handler.

Minimal architecture: no loop, no replanning. Fast and cheap.
Routes to Genie (structured), RAG (unstructured), or both (hybrid).
"""
import os
from databricks_langchain import ChatDatabricks
from databricks.vector_search.client import VectorSearchClient

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
CATALOG = os.getenv("CATALOG", "agentbench")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
GENIE_SPACE_ID = os.getenv("GENIE_SPACE_ID", "")
VS_INDEX = f"{CATALOG}.{SCHEMA}.protocol_amendments_vs_index"

llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
vsc = VectorSearchClient(disable_notice=True)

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
    idx = vsc.get_index(index_name=VS_INDEX)
    resp = idx.similarity_search(query_text=question, columns=["rationale_text"], num_results=5)
    chunks = [row[0] for row in resp.get("result", {}).get("data_array", [])]
    context = "\n\n---\n\n".join(chunks)
    answer_resp = llm.invoke(f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")
    return {"answer": answer_resp.content, "retrieved_context": chunks}


def invoke(question: str, genie_fn=None) -> dict:
    """Route question to appropriate handler.

    genie_fn: optional callable(question) -> dict with keys: answer, sql
    """
    route = classify(question)
    if route == "structured" and genie_fn:
        genie_out = genie_fn(question)
        return {"answer": genie_out.get("answer", ""), "route": route, "sql_generated": genie_out.get("sql")}
    elif route == "unstructured":
        rag_out = rag_answer(question)
        return {"answer": rag_out["answer"], "route": route, "retrieved_context": rag_out["retrieved_context"]}
    else:
        rag_out = rag_answer(question)
        genie_answer = ""
        if genie_fn:
            genie_out = genie_fn(question)
            genie_answer = genie_out.get("answer", "")
        merge = llm.invoke(
            f"Structured: {genie_answer}\nNarrative: {rag_out['answer']}\n\nQuestion: {question}\nSynthesized answer:"
        )
        return {"answer": merge.content, "route": route, "retrieved_context": rag_out["retrieved_context"]}
