"""A-01: ReAct Agent -- LLM reasons then acts, selecting from UC function toolkit.

Uses UCFunctionToolkit for tool-calling with clinical trial UC functions
and LangGraph's create_react_agent for the reasoning loop.
At init time, fetches a sample of trial IDs so the LLM knows valid values.
"""
import os

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "databricks-claude-sonnet-4-6")
CATALOG = os.getenv("CATALOG", "eswanson_demo")
SCHEMA = os.getenv("SCHEMA", "clinical_trials")

UC_FUNCTION_NAMES = [
    f"{CATALOG}.{SCHEMA}.get_ae_summary",
    f"{CATALOG}.{SCHEMA}.get_enrollment_funnel",
    f"{CATALOG}.{SCHEMA}.get_site_performance",
    f"{CATALOG}.{SCHEMA}.search_protocol_amendments",
    f"{CATALOG}.{SCHEMA}.get_survival_stats",
    f"{CATALOG}.{SCHEMA}.compare_arms",
    f"{CATALOG}.{SCHEMA}.get_patient_cohort",
]

_BASE_PROMPT = (
    "You are a clinical trial analyst with access to Unity Catalog functions. "
    "Think step-by-step: reason about what data you need, call the appropriate tool, "
    "observe the result, and repeat until you can provide a complete answer. "
    "Cite specific data points from tool outputs.\n\n"
    "CRITICAL: Every function parameter is REQUIRED and must not be null.\n\n"
    "DISCOVERY STRATEGY:\n"
    "- To find trials by disease/phase: use get_survival_stats(indication, phase, arm) "
    "or get_patient_cohort(indication, phase, ecog_max, prior_therapy).\n"
    "- To find protocol details: use search_protocol_amendments(trial_id, keyword).\n"
    "- For adverse events: use get_ae_summary(trial_id, grade_threshold) with grade_threshold=1.\n"
    "- For arm comparison: use compare_arms(trial_id, metric) with metric one of: "
    "ae_rate, median_os, median_pfs, discontinuation_rate.\n"
    "- For site metrics: use get_site_performance(trial_id, metric) with metric one of: "
    "screen_failure_rate, enrollment_rate, data_query_rate, protocol_deviation_count.\n"
    "- For enrollment: use get_enrollment_funnel(trial_id).\n"
    "- For patient cohorts: use get_patient_cohort(indication, phase, ecog_max, prior_therapy) "
    "where ecog_max is an int (e.g. 2) and prior_therapy is 'yes' or 'no'.\n\n"
    "Indications in the database: AML, Breast Cancer, CRC, DLBCL, GBM, Melanoma, NSCLC.\n"
    "Phases: Phase I, Phase II, Phase III, Phase IV.\n"
    "Arms: Treatment, Control.\n\n"
)

_agent = None
_trial_id_context = None


def _fetch_trial_ids() -> str:
    """Fetch a sample of trial IDs at startup so the LLM knows valid values."""
    global _trial_id_context
    if _trial_id_context is not None:
        return _trial_id_context
    try:
        from agents.shared import execute_sql
        sql = (
            f"SELECT trial_id, phase, indication, status "
            f"FROM `{CATALOG}`.`{SCHEMA}`.trials "
            f"ORDER BY trial_id LIMIT 20"
        )
        rows, _ = execute_sql(sql)
        if rows:
            lines = [f"- {r['trial_id']}: {r['phase']} {r['indication']} ({r['status']})" for r in rows]
            _trial_id_context = "SAMPLE TRIAL IDs (use these for trial_id parameters):\n" + "\n".join(lines)
        else:
            _trial_id_context = ""
    except Exception as e:
        print(f"[A01] Could not fetch trial IDs: {e}")
        _trial_id_context = ""
    return _trial_id_context


def _get_agent():
    global _agent
    if _agent is None:
        from databricks_langchain import ChatDatabricks, UCFunctionToolkit
        from langgraph.prebuilt import create_react_agent

        trial_context = _fetch_trial_ids()
        prompt = _BASE_PROMPT + trial_context

        llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0, max_tokens=2048)
        uc_toolkit = UCFunctionToolkit(function_names=UC_FUNCTION_NAMES)
        _agent = create_react_agent(llm, uc_toolkit.tools, prompt=prompt)
    return _agent


def _sum_token_usage(messages) -> int:
    """Sum total_tokens from response_metadata across all LLM responses."""
    total = 0
    for m in messages:
        meta = getattr(m, "response_metadata", None) or {}
        usage = meta.get("token_usage") or meta.get("usage") or {}
        total += int(usage.get("total_tokens") or usage.get("total_token_count") or 0)
    return total


def invoke(question: str) -> dict:
    result = _get_agent().invoke({"messages": [{"role": "user", "content": question}]})
    messages = result.get("messages", [])
    answer = messages[-1].content if messages else ""
    tool_calls = [
        {"function": m.name, "args": getattr(m, "artifact", {})}
        for m in messages if hasattr(m, "name") and m.name
    ]
    token_count = _sum_token_usage(messages)
    if token_count == 0:
        token_count = sum(len(getattr(m, "content", "") or "") for m in messages) // 4
    return {"answer": answer, "tool_calls": tool_calls, "token_count": token_count}
