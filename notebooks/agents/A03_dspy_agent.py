# Databricks notebook source
# MAGIC %md
# MAGIC # A-03: DSPy Optimized Agent
# MAGIC
# MAGIC DSPy treats prompts as **optimizable parameters**: define a signature (typed I/O), wrap it in a `ChainOfThought` module, then run an optimizer (`BootstrapFewShot`, `MIPROv2`) that tunes the prompt using the eval dataset as training signal. The result is a prompt that is calibrated to your data--not hand-tuned.
# MAGIC
# MAGIC **Teaching Point:** Prompt engineering is optimization, not art. DSPy makes that explicit: the same `Signature` with different optimizers produces measurably different behavior. The teaching artifact is the before/after comparison logged to MLflow.
# MAGIC
# MAGIC **Eval Focus:** Before-optimization vs. after-optimization Correctness on the same held-out set. Token efficiency of optimized vs. base prompts.

# COMMAND ----------

# MAGIC %pip install -U -qqqq dspy databricks-vectorsearch mlflow databricks-sdk databricks-langchain langchain-core
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "agentbench", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1: Conceptual Framing
# MAGIC
# MAGIC DSPy separates the **what** (signature: inputs -> outputs) from the **how** (optimized prompt). The `ClinicalRAGSignature` declares that given a question, SQL context, and RAG context, the module should produce an answer and reasoning chain. The optimizer finds few-shot examples and instruction prefixes that maximize your scorer on a training set.

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import dspy
import mlflow

LLM_ENDPOINT = "databricks-claude-sonnet-4-6"
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"

lm = dspy.LM(f"databricks/{LLM_ENDPOINT}", temperature=0.1, max_tokens=1024)
dspy.configure(lm=lm)

mlflow.dspy.autolog()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Minimal Implementation
# MAGIC
# MAGIC Define `ClinicalRAGSignature`, build `ClinicalRAGModule` wrapping `ChainOfThought`, wire retrieval, then run the base (un-optimized) module on a few questions. Next, run `BootstrapFewShot` optimization with a subset of the eval dataset, and compare.

# COMMAND ----------

class ClinicalRAGSignature(dspy.Signature):
    """Answer clinical trial questions using retrieved context."""
    question: str = dspy.InputField()
    sql_context: str = dspy.InputField(desc="Structured data from SQL queries")
    rag_context: str = dspy.InputField(desc="Protocol text from vector search")
    answer: str = dspy.OutputField(desc="Clinically precise answer with citations")
    reasoning: str = dspy.OutputField(desc="Step-by-step reasoning chain")


def _retrieve_rag(question: str, k: int = 5) -> str:
    rows = vs_search(PROTOCOL_VS_INDEX, question, ["rationale_text"], num_results=k)
    return "\n\n---\n\n".join(r.get("rationale_text", "") for r in rows)


class ClinicalRAGModule(dspy.Module):
    def __init__(self):
        self.generate = dspy.ChainOfThought(ClinicalRAGSignature)

    def forward(self, question: str, sql_context: str = "") -> dspy.Prediction:
        rag_context = _retrieve_rag(question)
        return self.generate(
            question=question,
            sql_context=sql_context or "(none)",
            rag_context=rag_context,
        )


base_module = ClinicalRAGModule()

demo_q = "What are the most common Grade 3+ adverse events in Phase III NSCLC trials?"
base_result = base_module(question=demo_q)
print("=== Base (un-optimized) ===")
print("Answer:", base_result.answer[:800])
print("Reasoning:", base_result.reasoning[:400])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Optimization with BootstrapFewShot
# MAGIC
# MAGIC Use a small training set from the eval dataset. The optimizer runs the module on each example, scores it, and selects few-shot demonstrations that maximize the metric.

# COMMAND ----------

eval_rows = load_eval_dataset(catalog, schema)
train_examples = []
for row in eval_rows[:20]:
    q = row.get("question")
    gold = row.get("gold_answer") or row.get("expected_response") or ""
    if q and gold:
        train_examples.append(dspy.Example(question=q, answer=gold).with_inputs("question"))


def simple_metric(example, pred, trace=None):
    return 1.0 if len(pred.answer) > 20 else 0.0


if len(train_examples) >= 3:
    optimizer = dspy.BootstrapFewShot(metric=simple_metric, max_bootstrapped_demos=3, max_labeled_demos=3)
    optimized_module = optimizer.compile(ClinicalRAGModule(), trainset=train_examples[:10])
    opt_result = optimized_module(question=demo_q)
    print("=== Optimized ===")
    print("Answer:", opt_result.answer[:800])
else:
    optimized_module = base_module
    print("Not enough training examples for optimization; using base module.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC The optimized module should produce more structured, evidence-grounded answers. Check MLflow traces to compare prompt length and few-shot examples inserted by the optimizer.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC **Scenario: optimization overfits.** If the training set is too small or homogeneous, the optimized prompt may specialize and fail on out-of-distribution questions. Compare the base vs. optimized module on a question style not in the training set.

# COMMAND ----------

ood_q = "What regulatory considerations apply to adaptive trial designs in rare diseases?"
print("=== Base on OOD ===")
print(base_module(question=ood_q).answer[:600])
print("\n=== Optimized on OOD ===")
print(optimized_module(question=ood_q).answer[:600])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 4: Evaluation Run
# MAGIC
# MAGIC Run `mlflow.genai.evaluate()` with the shared scorer set and log results.

# COMMAND ----------

# MAGIC %run ../evals/E01_scorer_definitions

# COMMAND ----------

# MAGIC %run ../helpers/common

# COMMAND ----------

# MAGIC %run ../evals/E00_predict_protocol

# COMMAND ----------

import dspy, mlflow

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
PROTOCOL_VS_INDEX = f"{catalog}.{schema}.vs_protocols_dense"

lm = dspy.LM(f"databricks/{LLM_ENDPOINT}", temperature=0.1, max_tokens=1024)
dspy.configure(lm=lm)


class ClinicalRAGSignature(dspy.Signature):
    """Answer clinical trial questions using retrieved context."""
    question: str = dspy.InputField()
    sql_context: str = dspy.InputField(desc="Structured data from SQL")
    rag_context: str = dspy.InputField(desc="Protocol text from vector search")
    answer: str = dspy.OutputField(desc="Clinically precise answer")
    reasoning: str = dspy.OutputField(desc="Step-by-step reasoning")


def _retrieve_rag(question, k=5):
    rows = vs_search(PROTOCOL_VS_INDEX, question, ["rationale_text"], num_results=k)
    return "\n---\n".join(r.get("rationale_text", "") for r in rows)


class ClinicalRAGModule(dspy.Module):
    def __init__(self):
        self.generate = dspy.ChainOfThought(ClinicalRAGSignature)

    def forward(self, question, sql_context=""):
        return self.generate(question=question, sql_context=sql_context or "(none)", rag_context=_retrieve_rag(question))


module = ClinicalRAGModule()


def _approach(question):
    result = module(question=question)
    return BenchmarkPrediction(answer=result.answer, retrieved_context=[_retrieve_rag(question)])


predict_fn = make_predict_fn(_approach, "A03")
eval_rows = load_eval_dataset(catalog, schema)
eval_data = [{"inputs": {"question": r["question"]}} for r in eval_rows if r.get("question")]
ensure_mlflow_request_ids(eval_data)

mlflow.set_experiment("/Shared/agentbench/A03_dspy_agent")
with mlflow.start_run(run_name="A03_dspy_base"):
    results = mlflow.genai.evaluate(data=eval_data, predict_fn=predict_fn, scorers=get_scorers("A03"))
display(results.metrics)
