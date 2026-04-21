"""A-03: DSPy Optimized Agent -- Prompts as optimizable parameters.

Uses DSPy signatures for the RAG pipeline and can be optimized with
BootstrapFewShot or MIPROv2 against the eval dataset.
"""
import os
import dspy
from databricks.vector_search.client import VectorSearchClient

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-6")
CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
VS_INDEX = f"{CATALOG}.{SCHEMA}.vs_protocols_dense"

lm = dspy.LM(f"databricks/{LLM_ENDPOINT}", temperature=0.1, max_tokens=1024)
dspy.configure(lm=lm)

vsc = VectorSearchClient(disable_notice=True)
vs_index = vsc.get_index(index_name=VS_INDEX)


def retrieve_context(query: str, num_results: int = 5) -> str:
    results = vs_index.similarity_search(
        query_text=query, columns=["rationale_text"], num_results=num_results
    )
    docs = [row[0] for row in results.get("result", {}).get("data_array", [])]
    return "\n\n---\n\n".join(docs)


class ClinicalRAGSignature(dspy.Signature):
    """Answer clinical trial questions using retrieved context."""
    question: str = dspy.InputField()
    sql_context: str = dspy.InputField(desc="Structured data from SQL queries")
    rag_context: str = dspy.InputField(desc="Protocol text from vector search")
    answer: str = dspy.OutputField(desc="Clinically precise answer with citations")
    reasoning: str = dspy.OutputField(desc="Step-by-step reasoning chain")


class ClinicalRAGModule(dspy.Module):
    def __init__(self):
        self.generate = dspy.ChainOfThought(ClinicalRAGSignature)

    def forward(self, question: str, sql_context: str = "") -> dspy.Prediction:
        rag_context = retrieve_context(question)
        return self.generate(
            question=question,
            sql_context=sql_context or "(none)",
            rag_context=rag_context,
        )


rag_module = ClinicalRAGModule()


def _get_dspy_tokens() -> int:
    """Extract token usage from DSPy LM history if available."""
    try:
        history = lm.history
        if not history:
            return 0
        total = 0
        for entry in history:
            usage = entry.get("usage") or entry.get("response", {}).get("usage") or {}
            total += int(usage.get("total_tokens") or 0)
        return total
    except Exception:
        return 0


def invoke(question: str, sql_context: str = "") -> dict:
    from agents.shared import query_table_metadata

    metadata_ctx = query_table_metadata(question, k=3)
    enriched_sql_ctx = f"{metadata_ctx}\n\n{sql_context}".strip() if metadata_ctx else sql_context
    result = rag_module(question=question, sql_context=enriched_sql_ctx)
    rag_ctx = retrieve_context(question)
    token_count = _get_dspy_tokens()
    if token_count == 0:
        total_text = len(question) + len(result.answer) + len(result.reasoning) + len(rag_ctx)
        token_count = total_text // 4
    return {
        "answer": result.answer,
        "reasoning": result.reasoning,
        "rag_context": rag_ctx,
        "token_count": token_count,
    }
