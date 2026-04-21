"""R-03: Genie Tool -- standalone module for serving endpoint deployment.

Routes question to a Databricks Genie Space for NL-to-SQL. Pure structured
retrieval -- no RAG, no custom SQL. Good for aggregation questions.
"""


def invoke(question: str) -> dict:
    from agents.shared import query_genie

    result = query_genie(question)
    answer = result["answer"]
    token_count = (len(question) + len(answer)) // 4
    return {
        "answer": answer,
        "sql_generated": result.get("sql"),
        "token_count": token_count,
    }
