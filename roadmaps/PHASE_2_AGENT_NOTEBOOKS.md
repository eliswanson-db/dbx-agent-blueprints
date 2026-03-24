# Phase 2 — Agent architecture notebooks (A-01 through A-07)

Detailed implementation guide for **seven** agent-pattern notebooks, each logged as an MLflow model and deployed to a **model serving** endpoint. Say **“implement Phase 2”** (or use the Cursor prompt at the end) to flesh out notebooks with working code, deployment, failure demos, and eval.

**Legacy notebooks** with reusable patterns live under **`legacy/`**. Key references:

| Legacy file | Pattern |
|-------------|---------|
| `legacy/02a_simple_rag.py` | LangGraph simple RAG with `VectorSearchRetriever` |
| `legacy/02b_parallel_rag.py` | LangGraph orchestrator with Send-based parallelism + judge node |
| `legacy/03_context_for_genie.py` | Multi-route agent: SQL, Genie, vector + Genie context rewrite |
| `legacy/04_evaluate_and_promote.py` | Abstract `ModelEvaluator`, MLflow evaluation, UC alias promotion |
| `legacy/05_deploy_agent.py` | Generic agent deployer with `databricks.agents`, `UCFunctionToolkit` |
| `legacy/06a_dspy_simple_rag.py` | DSPy ChainOfThought RAG + Vector Search, models-from-code logging |
| `legacy/07a_dspy_agent_supervisor.py` | DSPy ReAct supervisor with retrieval + summarization tools |
| `legacy/07b_custom_agent_supervisor.py` | Custom function-calling supervisor loop |
| `legacy/08_dspy_optimization.py` | DSPy MIPROv2 optimization with `mlflow.dspy.autolog()` |

---

## Objective

Implement **all seven** agent architecture notebooks (**A-01** … **A-07**) and **deploy each** as an **MLflow model serving** endpoint.

| ID | File |
|----|------|
| A-01 | `notebooks/agents/A01_react_agent.py` |
| A-02 | `notebooks/agents/A02_langgraph_agent.py` |
| A-03 | `notebooks/agents/A03_dspy_agent.py` |
| A-04 | `notebooks/agents/A04_simple_router.py` |
| A-05 | `notebooks/agents/A05_mas_supervisor.py` |
| A-06 | `notebooks/agents/A06_planner_executor.py` |
| A-07 | `notebooks/agents/A07_langgraph_dspy_hybrid.py` |

---

## Prerequisites

- **Phase 0 complete:** data, indexes, Genie, UC functions, eval dataset.
- **Phase 1 complete:** retrieval notebooks validate that data infrastructure works.
- **MLflow** tracking and **model serving** reachable from the cluster.
- Shared eval assets (e.g. **`BENCHMARK_SCORERS`**, **E02** benchmark) as defined in Phase 0/1 docs.

---

## Deployment guidance

After **each** agent notebook:

1. Log model with **`mlflow.langchain.log_model()`** or **`mlflow.dspy.log_model()`** (as appropriate).
2. Register in UC: **`agentbench.agents.<model_name>`** (align naming with your bundle conventions).
3. Deploy to serving using **`databricks.agents.deploy()`** (or equivalent documented in `legacy/05_deploy_agent.py`).
4. **Verify** endpoint health with a test query.
5. Run **E02** benchmark against this approach.

**Endpoint naming (suggested):** e.g. **`agentbench-a01-react-agent`** for A-01; extend consistently for A-02 … A-07.

---

## Per-notebook implementation spec

### A-01: ReAct agent — `A01_react_agent.py`

| | |
|--|--|
| **Pattern** | LLM reasons then acts in a loop using **UC function toolkit**. |
| **Key imports** | `langgraph`, **`databricks-langchain`** (`UCFunctionToolkit`), **`databricks-agents`**, **`mlflow`** |
| **Agent code** | `agents/react_agent/agent.py` |
| **Implementation** | (1) Create **`UCFunctionToolkit`** with all **8** clinical trial UC functions. (2) Build agent with **`create_tool_calling_agent`**. (3) Enable **`mlflow.langchain.autolog()`**. (4) Wrap as **`ChatAgent`** for model serving. (5) Log with **`mlflow.langchain.log_model()`**. |
| **Failure mode** | Multi-step question where the **first tool call** returns an **unexpected format**, cascading through subsequent reasoning steps. |
| **Deploy** | Register as MLflow model; serving endpoint e.g. **`agentbench-a01-react-agent`**. |
| **Legacy** | `legacy/05_deploy_agent.py` — UCFunctionToolkit + deployment; `legacy/02a_simple_rag.py` — LangGraph agent structure. |

---

### A-02: LangGraph multi-step — `A02_langgraph_agent.py`

| | |
|--|--|
| **Pattern** | **`StateGraph`** with typed state, explicit nodes and conditional edges. |
| **Nodes** | `query_parser`, `retrieval_router` (conditional), `sql_executor`, `rag_retriever`, `synthesizer`, `validator` |
| **State** | **`AgentState`** `TypedDict` — already defined in **`agents/langgraph_agent/agent.py`**. |
| **Implementation** | (1) Define each node function. (2) Build **`StateGraph`** with conditional edges based on **`question_type`**. (3) Add **validator** node that can loop back (**max 3** iterations). (4) Compile graph; show visualization. (5) Enable **`mlflow.langchain.autolog()`**. |
| **Failure mode** | Validator **loops too many times** on an **ambiguous** question. |
| **Legacy** | `legacy/02b_parallel_rag.py` — LangGraph `StateGraph` + Send pattern. |

---

### A-03: DSPy optimized — `A03_dspy_agent.py`

| | |
|--|--|
| **Pattern** | DSPy signatures + modules, optimized with **BootstrapFewShot** and **MIPRO**. |
| **Agent code** | **`ClinicalRAGSignature`** already in **`agents/dspy_agent/agent.py`**. |
| **Implementation** | (1) Define / use **`ClinicalRAGSignature`**. (2) Create **`ClinicalRAGModule`** wrapping **`ChainOfThought`**. (3) Add retriever integration (**vector search + SQL**). (4) Enable **`mlflow.dspy.autolog()`**. (5) Run **BootstrapFewShot** optimization against eval dataset **subset**. (6) Run **MIPROv2** optimization. (7) Log **before/after** scores to MLflow. (8) Deploy optimized program as MLflow model. |
| **Failure mode** | Optimization **overfits** to training subset, **degrades** on held-out **L4** questions. |
| **Legacy** | `legacy/06a_dspy_simple_rag.py` — DSPy + Vector Search + models-from-code; `legacy/08_dspy_optimization.py` — MIPROv2 + autolog. |

---

### A-04: Simple router — `A04_simple_router.py`

| | |
|--|--|
| **Pattern** | Classify question type, route to handler, **no loop**. |
| **Implementation** | (1) LLM classifies: **structured** / **unstructured** / **hybrid**. (2) Structured → **Genie API**. (3) Unstructured → **vector search + synthesis**. (4) Hybrid → **both** Genie + RAG, merge. (5) Wrap as **`ChatAgent`**. |
| **Failure mode** | Edge-case question that **does not fit** any category (e.g. needs structured data but phrased like a protocol question). |
| **Cost comparison** | Show **tokens + latency** vs. **A-02** and **A-05**. |

---

### A-05: MAS supervisor — `A05_mas_supervisor.py`

| | |
|--|--|
| **Pattern** | **Agent Bricks Supervisor** with subagents. |
| **Note** | Configured via **UI (Agent Bricks)**, not primarily custom code. |
| **Implementation** | (1) Document **UI setup** steps. (2) Configure subagents: **KA** endpoint (Knowledge Assistant), **Genie** space, **UC functions** agent. (3) Set supervisor **instructions** for question decomposition. (4) Test with benchmark questions. (5) Inspect **MLflow traces** for routing decisions. |
| **Failure mode** | Subagent **hallucination** where **KA** and **Genie** give **conflicting** answers. |
| **Legacy** | `legacy/07a_dspy_agent_supervisor.py`, `legacy/07b_custom_agent_supervisor.py` — supervisor **concepts** (pedagogy; implementation is Bricks UI). |

---

### A-06: Planner–executor — `A06_planner_executor.py`

| | |
|--|--|
| **Pattern** | Three-agent pipeline with **optional replan**. |
| **Implementation** | (1) **Planner:** LLM emits JSON plan `[{step, tool, query}, ...]`. (2) **Executor:** LangGraph graph iterates plan steps, calls tools. (3) **Critic:** Reviews final answer vs. original question. (4) If critic fails, **replan** (**max 2** replans). (5) All three LLM calls **traced** in MLflow. |
| **Failure mode** | Critic triggers **unnecessary replan** (false positive), wasting tokens and adding latency. |

---

### A-07: LangGraph + DSPy hybrid — `A07_langgraph_dspy_hybrid.py`

| | |
|--|--|
| **Pattern** | LangGraph orchestration with **DSPy-optimized** nodes. |
| **Implementation** | (1) LangGraph **`StateGraph`** for routing and state. (2) **`query_decomposer`** wraps **`dspy.ChainOfThought`**. (3) **`rag_synthesizer`** wraps DSPy RAG module (optimized with **BootstrapFewShot**). (4) **`sql_executor`** for structured queries. (5) **`final_synthesizer`** combines results. (6) Enable **both** **`mlflow.langchain.autolog()`** and **`mlflow.dspy.autolog()`**. |
| **Failure mode** | **Retrieval–synthesis contract drift** — DSPy node output **format** no longer matches what synthesizer expects after optimization changes **output structure**. |

---

## Cursor prompt

> Implement Phase 2 of AgentBench: flesh out all 7 agent architecture notebooks (A-01 through A-07) with working code. Each should: (1) implement the agent pattern, (2) log as MLflow model, (3) deploy to a serving endpoint, (4) demo a failure mode, (5) run eval. Use legacy code patterns from `legacy/`. The MAS Supervisor (A-05) is UI-configured, so focus on documentation and API testing.
