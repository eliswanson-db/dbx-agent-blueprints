"""A-03: DSPy Optimized Agent -- Prompts as optimizable parameters.

Uses DSPy signatures for the RAG pipeline and can be optimized with
BootstrapFewShot or MIPROv2 against the eval dataset.
"""
import os
import dspy
from databricks.vector_search.client import VectorSearchClient

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
CATALOG = os.getenv("CATALOG", "agentbench")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
VS_INDEX = f"{CATALOG}.{SCHEMA}.protocol_amendments_vs_index"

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


def invoke(question: str, sql_context: str = "") -> dict:
    result = rag_module(question=question, sql_context=sql_context)
    return {
        "answer": result.answer,
        "reasoning": result.reasoning,
        "rag_context": retrieve_context(question),
    }
