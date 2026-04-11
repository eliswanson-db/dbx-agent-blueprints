from dataclasses import dataclass, field


@dataclass
class Approach:
    name: str
    short_id: str  # e.g. "R01", "A01" — canonical ID used by E01 scorer map
    category: str  # "retrieval" or "agent"
    endpoint_name: str
    description: str
    teaching_point: str
    eval_focus: list[str]
    notebook_path: str
    deployed: bool = False
    deploy_module: str | None = None  # Python import path for packaged ChatAgent (06_deploy_endpoints)
    pip_extra: list[str] = field(default_factory=list)


APPROACHES: dict[str, Approach] = {
    "R01_prompt_stuffing": Approach(
        name="R-01: Prompt Stuffing",
        short_id="R01",
        category="retrieval",
        endpoint_name="agentbench-r01-prompt-stuffing",
        description="Dump all matching rows into context window. No retrieval.",
        teaching_point="Token cost explosion, context window limits.",
        eval_focus=["Correctness", "RelevanceToQuery", "Safety"],
        notebook_path="notebooks/retrieval/R01_prompt_stuffing.py",
        deployed=True,
        deploy_module="agents.retrieval.r01_prompt_stuffing",
        pip_extra=["databricks-langchain", "langchain-core"],
    ),
    "R02_simple_rag": Approach(
        name="R-02: Simple RAG",
        short_id="R02",
        category="retrieval",
        endpoint_name="agentbench-r02-simple-rag",
        description="Embed question, similarity_search, stuff top-k chunks.",
        teaching_point="Baseline semantic retrieval. Fails on structured data.",
        eval_focus=["Correctness", "RetrievalGroundedness", "RetrievalRelevance", "clinical_precision", "citation_accuracy"],
        notebook_path="notebooks/retrieval/R02_simple_rag.py",
        deployed=True,
        deploy_module="agents.retrieval.r02_simple_rag",
        pip_extra=["databricks-langchain", "langchain-core", "databricks-vectorsearch"],
    ),
    "R03_genie_tool": Approach(
        name="R-03: Genie Tool",
        short_id="R03",
        category="retrieval",
        endpoint_name="agentbench-r03-genie-tool",
        description="Route question to Genie for NL-to-SQL.",
        teaching_point="Strong on aggregations, weak on unstructured reasoning.",
        eval_focus=["Correctness", "sql_correctness"],
        notebook_path="notebooks/retrieval/R03_genie_tool.py",
        deployed=True,
        deploy_module="agents.retrieval.r03_genie_tool",
        pip_extra=[],
    ),
    "R04_genie_plus_rag": Approach(
        name="R-04: Genie + RAG Fusion",
        short_id="R04",
        category="retrieval",
        endpoint_name="agentbench-r04-genie-plus-rag",
        description="Genie for structured + vector search for unstructured, merged.",
        teaching_point="Fusion retrieval. Synthesis quality matters.",
        eval_focus=["Correctness", "RetrievalGroundedness", "RetrievalRelevance", "sql_correctness"],
        notebook_path="notebooks/retrieval/R04_genie_plus_rag.py",
    ),
    "R05_parallel_vs_sequential": Approach(
        name="R-05: Parallel vs. Sequential",
        short_id="R05",
        category="retrieval",
        endpoint_name="agentbench-r05-parallel-sequential",
        description="Fan out vs. chain Genie + RAG calls.",
        teaching_point="Latency vs. quality tradeoff. Pareto frontier.",
        eval_focus=["Correctness", "RetrievalGroundedness", "RetrievalRelevance"],
        notebook_path="notebooks/retrieval/R05_parallel_vs_sequential.py",
    ),
    "R06_uc_functions_rag": Approach(
        name="R-06: UC Functions + RAG",
        short_id="R06",
        category="retrieval",
        endpoint_name="agentbench-r06-uc-functions-rag",
        description="LLM tool-calls UC functions, then enriches with RAG.",
        teaching_point="Typed, deterministic tool calls vs. free-form SQL.",
        eval_focus=["Correctness", "ToolCallCorrectness", "ToolCallEfficiency", "RetrievalGroundedness"],
        notebook_path="notebooks/retrieval/R06_uc_functions_rag.py",
    ),
    "R07_custom_sql_writer": Approach(
        name="R-07: Custom SQL Writer",
        short_id="R07",
        category="retrieval",
        endpoint_name="agentbench-r07-custom-sql-writer",
        description="LLM writes and executes arbitrary SQL.",
        teaching_point="Maximum flexibility, maximum risk.",
        eval_focus=["Correctness", "sql_correctness", "Safety"],
        notebook_path="notebooks/retrieval/R07_custom_sql_writer.py",
    ),
    "R08_planning_vs_retrieval": Approach(
        name="R-08: Plan-first vs. Retrieve-first",
        short_id="R08",
        category="retrieval",
        endpoint_name="agentbench-r08-planning-retrieval",
        description="Plan then retrieve vs. retrieve then refine plan.",
        teaching_point="Performance gap reversal on ambiguous vs. specific questions.",
        eval_focus=["Correctness", "RetrievalGroundedness", "RetrievalRelevance"],
        notebook_path="notebooks/retrieval/R08_planning_vs_retrieval.py",
    ),
    "R09_enriched_genie": Approach(
        name="R-09: Enriched Genie",
        short_id="R09",
        category="retrieval",
        endpoint_name="agentbench-r09-enriched-genie",
        description="UC functions + RAG as context enrichers for Genie.",
        teaching_point="Most sophisticated single-agent retrieval pattern.",
        eval_focus=["Correctness", "ToolCallCorrectness", "RetrievalGroundedness", "sql_correctness"],
        notebook_path="notebooks/retrieval/R09_enriched_genie.py",
    ),
    "A01_react_agent": Approach(
        name="A-01: ReAct Agent",
        short_id="A01",
        category="agent",
        endpoint_name="agentbench-a01-react-agent",
        description="LLM reasons then acts in a loop, selecting UC tools.",
        teaching_point="Early tool errors cascade through reasoning chain.",
        eval_focus=["Correctness", "ToolCallCorrectness", "RetrievalGroundedness", "sql_correctness", "clinical_precision"],
        notebook_path="notebooks/agents/A01_react_agent.py",
        deployed=True,
        deploy_module="agents.react_agent.agent",
        pip_extra=["databricks-langchain", "langchain-core", "langgraph"],
    ),
    "A02_langgraph_agent": Approach(
        name="A-02: LangGraph Multi-Step",
        short_id="A02",
        category="agent",
        endpoint_name="agentbench-a02-langgraph-agent",
        description="Graph-based orchestration with explicit state.",
        teaching_point="State is explicit and debuggable.",
        eval_focus=["Correctness", "ToolCallCorrectness", "RetrievalGroundedness", "sql_correctness", "clinical_precision"],
        notebook_path="notebooks/agents/A02_langgraph_agent.py",
        deployed=True,
        deploy_module="agents.langgraph_agent.agent",
        pip_extra=["databricks-langchain", "langchain-core", "langgraph", "databricks-vectorsearch"],
    ),
    "A03_dspy_agent": Approach(
        name="A-03: DSPy Optimized",
        short_id="A03",
        category="agent",
        endpoint_name="agentbench-a03-dspy-agent",
        description="DSPy signatures with BootstrapFewShot / MIPRO optimization.",
        teaching_point="Prompts as optimizable parameters.",
        eval_focus=["Correctness", "ToolCallCorrectness", "RetrievalGroundedness", "sql_correctness", "clinical_precision"],
        notebook_path="notebooks/agents/A03_dspy_agent.py",
        deployed=True,
        deploy_module="agents.dspy_agent.agent",
        pip_extra=["databricks-langchain", "langchain-core", "databricks-vectorsearch", "dspy-ai"],
    ),
    "A04_simple_router": Approach(
        name="A-04: Simple Router",
        short_id="A04",
        category="agent",
        endpoint_name="agentbench-a04-simple-router",
        description="Classify question type, route to Genie or RAG or both.",
        teaching_point="Fast, cheap, explainable -- but brittle on edges.",
        eval_focus=["Correctness", "ToolCallCorrectness", "RetrievalGroundedness", "sql_correctness", "clinical_precision"],
        notebook_path="notebooks/agents/A04_simple_router.py",
        deployed=True,
        deploy_module="agents.simple_router.agent",
        pip_extra=["databricks-langchain", "langchain-core", "databricks-vectorsearch"],
    ),
    "A05_mas_supervisor": Approach(
        name="A-05: MAS Supervisor",
        short_id="A05",
        category="agent",
        endpoint_name="agentbench-a05-mas-supervisor",
        description="Agent Bricks Supervisor with KA + Genie + UC subagents.",
        teaching_point="Handles complex multi-step, but coordination overhead.",
        eval_focus=["Correctness", "ToolCallCorrectness", "RetrievalGroundedness", "sql_correctness", "clinical_precision"],
        notebook_path="notebooks/agents/A05_mas_supervisor.py",
    ),
    "A06_planner_executor": Approach(
        name="A-06: Planner-Executor",
        short_id="A06",
        category="agent",
        endpoint_name="agentbench-a06-planner-executor",
        description="Planner -> Executor -> Critic with optional replan.",
        teaching_point="Explicit plans are auditable. Critics add quality gates.",
        eval_focus=["Correctness", "ToolCallCorrectness", "RetrievalGroundedness", "sql_correctness", "clinical_precision"],
        notebook_path="notebooks/agents/A06_planner_executor.py",
        deployed=True,
        deploy_module="agents.planner_executor.agent",
        pip_extra=["databricks-langchain", "langchain-core", "langgraph", "databricks-vectorsearch"],
    ),
    "A07_langgraph_dspy_hybrid": Approach(
        name="A-07: LangGraph + DSPy Hybrid",
        short_id="A07",
        category="agent",
        endpoint_name="agentbench-a07-langgraph-dspy-hybrid",
        description="LangGraph orchestration with DSPy-optimized nodes.",
        teaching_point="Highest-effort, highest-quality. Frameworks are complementary.",
        eval_focus=["Correctness", "ToolCallCorrectness", "RetrievalGroundedness", "sql_correctness", "clinical_precision", "citation_accuracy"],
        notebook_path="notebooks/agents/A07_langgraph_dspy_hybrid.py",
        deployed=True,
        deploy_module="agents.langgraph_dspy_hybrid.agent",
        pip_extra=["databricks-langchain", "langchain-core", "langgraph", "databricks-vectorsearch", "dspy-ai"],
    ),
}


def deploy_specs() -> dict[str, dict]:
    """short_id -> {module, endpoint_name, pip_extra} for serving deployment."""
    out: dict[str, dict] = {}
    for a in APPROACHES.values():
        if a.deploy_module:
            out[a.short_id] = {
                "module": a.deploy_module,
                "endpoint_name": a.endpoint_name,
                "pip_extra": list(a.pip_extra),
            }
    return out
