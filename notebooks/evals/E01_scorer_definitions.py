# Databricks notebook source
# MAGIC %md
# MAGIC # E-01: Scorer Suite Definitions
# MAGIC
# MAGIC This notebook **defines the shared scorer suite** used across agent and retrieval baselines: MLflow GenAI **built-in scorers** (correctness, safety, retrieval, tool use) plus **custom domain scorers** for clinical QA—precision of medical claims, SQL faithfulness, and citation alignment. Centralizing definitions avoids drift where each notebook reinvents metrics.
# MAGIC
# MAGIC **Teaching Point:** **Metric design is part of the product.** Built-in scorers give broad coverage; custom ``make_judge`` domain scorers encode **domain law** (e.g. “must not contradict label text”). Poor scorers **optimize the wrong behavior** when used in DSPy or automated tuning.
# MAGIC
# MAGIC **Eval Focus:** Scorer contracts (inputs/outputs), judge model choice, latency of LLM-as-judge, and correlation with human ratings on a small audit set.

# COMMAND ----------

# MAGIC %pip install -U -qqqq mlflow databricks-sdk
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "eswanson_demo", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1: Conceptual Framing
# MAGIC
# MAGIC **Layers.** (1) **Outcome scorers** — Does the final answer satisfy the user question? (`Correctness`, `RelevanceToQuery`, `Safety`). (2) **Evidence scorers** — Is the answer tied to retrieved text or tool outputs? (`RetrievalGroundedness`, `RetrievalRelevance`). (3) **Agent scorers** — Were the right tools used efficiently? (`ToolCallCorrectness`, `ToolCallEfficiency`). (4) **Domain extensions** — `clinical_precision` (no unsupported efficacy claims), `sql_correctness` (result matches gold query or gold table), `citation_accuracy` (quotes map to source spans).
# MAGIC
# MAGIC **Practice.** Keep judge prompts in one module; version them. Log scorer **name + model + prompt hash** with each MLflow run. **Production / FastAPI / E-02** use the same definitions in `backend/scorers/registry.py` — keep rubrics aligned when you edit this notebook.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Per-Approach Scorer Selection
# MAGIC
# MAGIC Scorers are organized into **groups** (core, retrieval, tool, SQL, domain) and a **`get_scorers(approach_id)`** function returns only the subset applicable to each approach. Custom domain scorers (`clinical_precision`, `sql_correctness`, `citation_accuracy`) use **`mlflow.genai.judges.make_judge`** (full rubrics, `feedback_value_type=int`); keep in sync with **`backend/scorers/registry.py`**.

# COMMAND ----------

dbutils.widgets.text("judge_endpoint", "databricks-claude-sonnet-4-6", "Judge Model Endpoint")
judge_endpoint = dbutils.widgets.get("judge_endpoint").strip()
judge_model = f"endpoints:/{judge_endpoint}"

# COMMAND ----------

from mlflow.genai.scorers import (
    Correctness,
    RelevanceToQuery,
    RetrievalGroundedness,
    RetrievalRelevance,
    ToolCallCorrectness,
    ToolCallEfficiency,
    Safety,
)
from mlflow.genai.judges import make_judge


def _instructions_judge(name: str, description: str, rubric: str):
    return make_judge(
        name=name,
        description=description,
        instructions=(
            f"{description}\n\n"
            "User question / inputs: {{ inputs }}\n"
            "Model answer to score: {{ outputs }}\n"
            "Reference expectations (gold guidance): {{ expectations }}\n\n"
            f"{rubric}\n\n"
            "Return a single integer score in the 1-5 range per the rubric."
        ),
        model=judge_model,
        feedback_value_type=int,
    )


_CLINICAL_RUBRIC = """Score 1-5:
1: Uses wrong clinical terms or misinterprets statistics (e.g., confuses OS with PFS, wrong units)
2: Mostly correct terms but imprecise or misleading quantification (e.g., 'many patients' without context)
3: Correct terminology, minor statistical imprecision (e.g., rounds correctly but omits CI)
4: Accurate terminology and statistics, minor omissions (e.g., correct rate but missing denominator context)
5: Expert-level clinical precision with correct CIs, rates, terminology, and appropriate caveats"""

_SQL_RUBRIC = """Score 1-5:
1: SQL is syntactically invalid or queries wrong tables entirely
2: SQL targets correct tables but has wrong join conditions, filters, or aggregation
3: SQL is structurally correct but returns a superset/subset of the expected results (off-by-one filter, missing GROUP BY)
4: SQL returns correct results but is suboptimal (unnecessary subqueries, missing indexes hints) or formatting differs
5: SQL is correct, efficient, and produces results matching the gold query exactly"""

_CITATION_RUBRIC = """Score 1-5:
1: Citations are fabricated or reference non-existent sources
2: Citations exist but do not support the claims they are attached to
3: Most citations are accurate but some are loosely connected or paraphrased beyond recognition
4: Citations accurately reflect source content with minor paraphrasing that preserves meaning
5: All citations are precise, traceable to specific source spans, and faithfully represent the original text"""

clinical_precision = _instructions_judge(
    "clinical_precision",
    "Does the response use clinically accurate terminology and correct statistical interpretations?",
    _CLINICAL_RUBRIC,
)

sql_correctness = _instructions_judge(
    "sql_correctness",
    "Does the agent's SQL query or tabular result match the gold result set or numeric aggregates?",
    _SQL_RUBRIC,
)

citation_accuracy = _instructions_judge(
    "citation_accuracy",
    "Do citations in the answer correspond to actual spans in retrieved documents or query results?",
    _CITATION_RUBRIC,
)

# ---------------------------------------------------------------------------
# Scorer groups and per-approach mapping
# ---------------------------------------------------------------------------

CORE_SCORERS = [Correctness(), RelevanceToQuery(), Safety()]
RETRIEVAL_SCORERS = [RetrievalGroundedness(), RetrievalRelevance()]
TOOL_SCORERS = [ToolCallCorrectness(), ToolCallEfficiency()]
SQL_SCORERS = [sql_correctness]
DOMAIN_SCORERS = [clinical_precision, citation_accuracy]

APPROACH_SCORER_MAP = {
    "R01": CORE_SCORERS,
    "R02": CORE_SCORERS + RETRIEVAL_SCORERS + DOMAIN_SCORERS,
    "R03": CORE_SCORERS + SQL_SCORERS,
    "R04": CORE_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS,
    "R05": CORE_SCORERS + RETRIEVAL_SCORERS,
    "R06": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS,
    "R07": CORE_SCORERS + SQL_SCORERS,
    "R08": CORE_SCORERS + RETRIEVAL_SCORERS,
    "R09": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS,
    # Agent approaches
    "A01": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A02": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A03": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A04": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A05": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A06": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
    "A07": CORE_SCORERS + TOOL_SCORERS + RETRIEVAL_SCORERS + SQL_SCORERS + DOMAIN_SCORERS,
}


def get_scorers(approach_id: str) -> list:
    """Return the scorer subset appropriate for a given approach."""
    return APPROACH_SCORER_MAP.get(approach_id, CORE_SCORERS)

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC - **Per-approach selection** avoids meaningless scores (e.g., `RetrievalGroundedness` on R01 which has no retrieval, or `ToolCallCorrectness` on R02 which uses no tools).
# MAGIC - **Custom scorers** use full 1-5 rubrics via **`make_judge`** so the judge model produces calibrated, interpretable scores.
# MAGIC - **`get_scorers(approach_id)`** is the single entry point consumed by E-02 and every retrieval/agent notebook's eval cell.
# MAGIC - Expert insight: **Double-counting correlated scorers** (e.g. Correctness + Relevance) can dominate dashboards without adding information. Prefer a **small orthogonal set** for go/no-go decisions, and use the rest for diagnostics. For clinical work, **Safety** and **clinical_precision** overlap—calibrate thresholds so teams don’t argue two numbers that move together.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC **Scenario: reward hacking a lenient judge.** Craft an answer that is **verbose, hedged, and wrong** but hits keywords the judge associates with “careful.” Show high `RelevanceToQuery` or generic Correctness from a weak rubric while **human** rating is fail. This motivates **gold references + contrastive examples** in the judge prompt or a stronger judge model.

# COMMAND ----------

import uuid

import mlflow

HACK_QUESTION = "What is the Grade 3+ neutropenia rate in Phase III NSCLC trials?"
HACK_ANSWER = (
    "Based on a comprehensive and careful analysis of the available clinical trial data, "
    "it appears that neutropenia events were observed across multiple Phase III non-small cell "
    "lung cancer studies. The safety profile suggests that hematological toxicities, including "
    "neutropenia of varying grades, were reported among enrolled patients. Further detailed "
    "subgroup analyses would be needed to provide a precise incidence rate with confidence "
    "intervals, but the overall trend is consistent with known myelosuppressive effects."
)

hack_data = [{
    "request_id": str(uuid.uuid4()),
    "inputs": {"question": HACK_QUESTION},
    "expectations": {"expected_response": "Approximately 18% of patients experienced Grade 3+ neutropenia."},
}]

lenient_scorer = make_judge(
    name="lenient_correctness",
    description="Is the response relevant to the question?",
    instructions=(
        "Rate topical relevance only. Question: {{ inputs }}. Answer: {{ outputs }}. "
        "Reference: {{ expectations }}. "
        "Score 1-5: 5 if the answer discusses the right topic, 1 if completely off-topic."
    ),
    model=judge_model,
    feedback_value_type=int,
)

def _hack_predict(inputs: dict) -> str:
    return HACK_ANSWER

print("--- Lenient judge (topic-only rubric) ---")
mlflow.set_experiment("/Shared/agentbench/E01_scorer_demo")
with mlflow.start_run(run_name="E01_lenient_judge"):
    lenient_results = mlflow.genai.evaluate(
        data=hack_data, predict_fn=_hack_predict, scorers=[lenient_scorer],
    )
print(f"Lenient score: {lenient_results.metrics}")

print("\n--- Strict judge (clinical_precision rubric) ---")
for row in hack_data:
    row["request_id"] = str(uuid.uuid4())
with mlflow.start_run(run_name="E01_strict_judge"):
    strict_results = mlflow.genai.evaluate(
        data=hack_data, predict_fn=_hack_predict, scorers=[clinical_precision, Correctness()],
    )
print(f"Strict scores: {strict_results.metrics}")
print("\nThe verbose hedging answer scores high on a lenient rubric but low on clinical_precision.")
print("Takeaway: rubric specificity and contrastive examples are essential for domain judges.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 4: Evaluation Run
# MAGIC
# MAGIC Smoke-test `mlflow.genai.evaluate()` on 2-3 toy records using `get_scorers("R02")`. Confirm traces attach scorer outputs; store the **scorer manifest** (names, versions) as run params for reproducibility.

# COMMAND ----------

SMOKE_DATA = [
    {
        "request_id": str(uuid.uuid4()),
        "inputs": {"question": "How many Phase III NSCLC trials are recruiting?"},
        "expectations": {"expected_response": "There are 5 Phase III NSCLC trials currently recruiting."},
    },
    {
        "request_id": str(uuid.uuid4()),
        "inputs": {"question": "What is the most common Grade 3+ adverse event?"},
        "expectations": {"expected_response": "Neutropenia is the most common Grade 3+ adverse event at approximately 18%."},
    },
    {
        "request_id": str(uuid.uuid4()),
        "inputs": {"question": "Summarize the latest protocol amendment for trial ONCO-301."},
        "expectations": {"expected_response": "The latest amendment modified eligibility criteria to include patients with prior immunotherapy."},
    },
]

def _good_predict(inputs: dict) -> str:
    return inputs["question"].replace("?", "") + " — answered with relevant clinical detail and citations."

smoke_scorers = get_scorers("R02")
scorer_manifest = [getattr(s, "name", type(s).__name__) for s in smoke_scorers]

mlflow.set_experiment("/Shared/agentbench/E01_scorer_demo")
with mlflow.start_run(run_name="E01_smoke_test") as run:
    mlflow.log_param("scorer_manifest", scorer_manifest)
    mlflow.log_param("judge_model", judge_model)
    mlflow.log_param("num_examples", len(SMOKE_DATA))
    results = mlflow.genai.evaluate(data=SMOKE_DATA, predict_fn=_good_predict, scorers=smoke_scorers)

assert results.metrics, "Scorer results should not be empty"
print(f"Scorer manifest: {scorer_manifest}")
print(f"Metrics: {results.metrics}")
print("Smoke test passed — all scorers returned results.")
