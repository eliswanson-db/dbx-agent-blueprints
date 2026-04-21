"""R-01: Prompt Stuffing -- standalone module for serving endpoint deployment.

Dumps rows from ALL clinical trial tables into the LLM context window.
No retrieval ranking -- pure context-window saturation baseline.
"""
import os
import textwrap
from databricks_langchain import ChatDatabricks
from langchain_core.messages import HumanMessage, SystemMessage

CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")
LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-6")

SYSTEM_PROMPT = textwrap.dedent("""\
    You are a clinical trial data analyst. Answer questions using ONLY the provided context.
    The context includes data from multiple tables: trials, patients, adverse_events,
    lab_results, protocol_amendments, and site_performance. Cross-reference across tables
    using trial_id and patient_id. Cite specific data points when possible.
    Use precise clinical terminology and include relevant statistics.""")

TABLES_SQL = {
    "trials": f"""
        SELECT trial_id, phase, indication, sponsor, status, primary_endpoint,
               start_year, enrollment_target, prior_therapy_required, has_biomarker_stratification
        FROM `{CATALOG}`.`{SCHEMA}`.trials LIMIT 50""",
    "patients": f"""
        SELECT patient_id, trial_id, arm, age, sex, ecog_score,
               prior_lines_of_therapy, discontinuation_reason,
               overall_survival_days, progression_free_survival_days
        FROM `{CATALOG}`.`{SCHEMA}`.patients LIMIT 50""",
    "adverse_events": f"""
        SELECT patient_id, trial_id, ae_term, soc, grade, relatedness,
               action_taken, led_to_discontinuation
        FROM `{CATALOG}`.`{SCHEMA}`.adverse_events LIMIT 50""",
    "lab_results": f"""
        SELECT patient_id, visit_day, test_name, value, unit, flag
        FROM `{CATALOG}`.`{SCHEMA}`.lab_results LIMIT 50""",
    "protocol_amendments": f"""
        SELECT trial_id, amendment_type, version_number, rationale_text
        FROM `{CATALOG}`.`{SCHEMA}`.protocol_amendments LIMIT 30""",
    "site_performance": f"""
        SELECT site_id, trial_id, country, screen_failure_rate,
               enrollment_rate, data_query_rate, protocol_deviation_count
        FROM `{CATALOG}`.`{SCHEMA}`.site_performance LIMIT 30""",
}


def invoke(question: str) -> dict:
    from agents.shared import execute_sql

    sections = []
    for table_name, sql in TABLES_SQL.items():
        _rows, formatted = execute_sql(sql)
        sections.append(f"=== {table_name} ===\n{formatted}")
    ctx = "\n\n".join(sections)

    user = f"Context (clinical trial data):\n{ctx}\n\nQuestion:\n{question}"
    llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user)])
    answer = resp.content if isinstance(resp.content, str) else str(resp.content)
    meta = getattr(resp, "response_metadata", {}) or {}
    usage = meta.get("token_usage") or meta.get("usage") or {}
    tokens = int(usage.get("total_tokens") or usage.get("total_token_count") or 0)
    if tokens == 0:
        tokens = (len(SYSTEM_PROMPT) + len(user) + len(answer)) // 4
    return {"answer": answer, "token_count": tokens}
