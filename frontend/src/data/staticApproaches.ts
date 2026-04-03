import type { Approach } from "@/api/client";

/** Fallback catalog when `/api/approaches` is unavailable. Mirrors backend APPROACHES registry. */
export const STATIC_APPROACHES: Approach[] = [
  // Retrieval approaches
  { id: "R01_prompt_stuffing", short_id: "R01", name: "R-01: Prompt Stuffing", category: "retrieval", description: "Dump all matching rows into context window. No retrieval.", teaching_point: "Token cost explosion, context window limits.", deployed: true },
  { id: "R02_simple_rag", short_id: "R02", name: "R-02: Simple RAG", category: "retrieval", description: "Embed question, similarity_search, stuff top-k chunks.", teaching_point: "Baseline semantic retrieval. Fails on structured data.", deployed: true },
  { id: "R03_genie_tool", short_id: "R03", name: "R-03: Genie Tool", category: "retrieval", description: "Route question to Genie for NL-to-SQL.", teaching_point: "Strong on aggregations, weak on unstructured reasoning.", deployed: true },
  { id: "R04_genie_plus_rag", short_id: "R04", name: "R-04: Genie + RAG Fusion", category: "retrieval", description: "Genie for structured + vector search for unstructured, merged.", teaching_point: "Fusion retrieval. Synthesis quality matters.", deployed: false },
  { id: "R05_parallel_vs_sequential", short_id: "R05", name: "R-05: Parallel vs. Sequential", category: "retrieval", description: "Fan out vs. chain Genie + RAG calls.", teaching_point: "Latency vs. quality tradeoff. Pareto frontier.", deployed: false },
  { id: "R06_uc_functions_rag", short_id: "R06", name: "R-06: UC Functions + RAG", category: "retrieval", description: "LLM tool-calls UC functions, then enriches with RAG.", teaching_point: "Typed, deterministic tool calls vs. free-form SQL.", deployed: false },
  { id: "R07_custom_sql_writer", short_id: "R07", name: "R-07: Custom SQL Writer", category: "retrieval", description: "LLM writes and executes arbitrary SQL.", teaching_point: "Maximum flexibility, maximum risk.", deployed: false },
  { id: "R08_planning_vs_retrieval", short_id: "R08", name: "R-08: Plan-first vs. Retrieve-first", category: "retrieval", description: "Plan then retrieve vs. retrieve then refine plan.", teaching_point: "Performance gap reversal on ambiguous vs. specific questions.", deployed: false },
  { id: "R09_enriched_genie", short_id: "R09", name: "R-09: Enriched Genie", category: "retrieval", description: "UC functions + RAG as context enrichers for Genie.", teaching_point: "Most sophisticated single-agent retrieval pattern.", deployed: false },
  // Agent approaches
  { id: "A01_react_agent", short_id: "A01", name: "A-01: ReAct Agent", category: "agent", description: "LLM reasons then acts in a loop, selecting UC tools.", teaching_point: "Early tool errors cascade through reasoning chain.", deployed: true },
  { id: "A02_langgraph_agent", short_id: "A02", name: "A-02: LangGraph Multi-Step", category: "agent", description: "Graph-based orchestration with explicit state.", teaching_point: "State is explicit and debuggable.", deployed: false },
  { id: "A03_dspy_agent", short_id: "A03", name: "A-03: DSPy Optimized", category: "agent", description: "DSPy signatures with BootstrapFewShot / MIPRO optimization.", teaching_point: "Prompts as optimizable parameters.", deployed: false },
  { id: "A04_simple_router", short_id: "A04", name: "A-04: Simple Router", category: "agent", description: "Classify question type, route to Genie or RAG or both.", teaching_point: "Fast, cheap, explainable -- but brittle on edges.", deployed: true },
  { id: "A05_mas_supervisor", short_id: "A05", name: "A-05: MAS Supervisor", category: "agent", description: "Agent Bricks Supervisor with KA + Genie + UC subagents.", teaching_point: "Handles complex multi-step, but coordination overhead.", deployed: false },
  { id: "A06_planner_executor", short_id: "A06", name: "A-06: Planner-Executor", category: "agent", description: "Planner -> Executor -> Critic with optional replan.", teaching_point: "Explicit plans are auditable. Critics add quality gates.", deployed: false },
  { id: "A07_langgraph_dspy_hybrid", short_id: "A07", name: "A-07: LangGraph + DSPy Hybrid", category: "agent", description: "LangGraph orchestration with DSPy-optimized nodes.", teaching_point: "Highest-effort, highest-quality. Frameworks are complementary.", deployed: false },
];
