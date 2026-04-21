# Databricks notebook source
# MAGIC %md
# MAGIC # E-03: Benchmark Results Analysis
# MAGIC
# MAGIC Reads **`benchmark_results`** (produced by E-02) and produces **comparative analysis**: rankings by **quality tier**, **Pareto** plots (correctness vs latency, vs tokens, and vs estimated USD when E-02 logged `estimated_cost_usd_mean`), and **tier** breakdowns. Outputs support slide-ready charts and CSV exports.
# MAGIC
# MAGIC **Teaching Point:** **Leaderboards lie without tradeoffs.** A single "best accuracy" row hides p95 latency and failure rates. Pareto and dominance analysis make **architecture choices** defensible to engineering and product.
# MAGIC
# MAGIC **Eval Focus:** Dominance relations, sensitivity to outlier examples, and cohort breakdowns (e.g. hybrid vs. SQL-only questions).

# COMMAND ----------

# MAGIC %pip install -U -qqqq mlflow databricks-sdk matplotlib
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "eswanson_demo", "Catalog")
dbutils.widgets.text("schema", "clinical_trials", "Schema")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

BENCHMARK_TABLE = f"{catalog}.evals.benchmark_results"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1: Conceptual Framing
# MAGIC
# MAGIC **Queries.** Aggregate per `approach_name`: mean/median `Correctness` (or primary scorer), p95 `latency_ms`, fraction `error IS NOT NULL`, optional `total_tokens` sum. **Tiers** -- bin approaches into "fast / balanced / max quality" using thresholds on score and latency. **Pareto** -- scatter with non-dominated points highlighted (maximize score, minimize latency).
# MAGIC
# MAGIC **Cost efficiency** — E-02 logs **`latency_ms`**, **`token_count`**, and optional **`estimated_cost_usd`** (synthetic scorer `estimated_cost_usd_mean`). Pareto charts below use latency, tokens, and USD when cost rows exist.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2: Analysis Implementation

# COMMAND ----------

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

df_spark = spark.table(BENCHMARK_TABLE)
if "estimated_cost_usd" not in df_spark.columns:
    from pyspark.sql import functions as F

    df_spark = df_spark.withColumn("estimated_cost_usd", F.lit(0.0))
df = df_spark.toPandas()

print(f"Loaded {len(df)} rows from {BENCHMARK_TABLE}")
print(f"Approaches: {sorted(df['approach'].unique())}")
print(f"Scorers: {sorted(df['scorer'].unique())}")
print(f"Tiers: {sorted(df['tier'].unique())}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 1: Ranked bar chart -- mean Correctness by approach

# COMMAND ----------

correctness_mask = df["scorer"].str.contains("Correctness", case=False, na=False)
if correctness_mask.any():
    correctness_df = df[correctness_mask].groupby("approach")["score"].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    correctness_df.plot(kind="barh", ax=ax)
    ax.set_xlabel("Mean Correctness Score")
    ax.set_title("AgentBench: Mean Correctness by Approach")
    ax.set_xlim(0, max(correctness_df.max() * 1.1, 1.0))
    for i, v in enumerate(correctness_df.values):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    display(fig)
    plt.close(fig)
else:
    print("No Correctness scorer results found. Run E-02 first.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 2: Scorer heatmap -- approach x scorer

# COMMAND ----------

pivot = df[df["scorer"] != "error"].pivot_table(
    index="approach", columns="scorer", values="score", aggfunc="mean"
).fillna(0)

if not pivot.empty:
    fig, ax = plt.subplots(figsize=(max(12, len(pivot.columns) * 1.2), max(6, len(pivot) * 0.5)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=5)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im, ax=ax, label="Score")
    ax.set_title("AgentBench: Scorer Heatmap (Approach x Scorer)")
    plt.tight_layout()
    display(fig)
    plt.close(fig)
else:
    print("No data for heatmap.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 3: Pareto scatter -- correctness vs. latency, tokens, and estimated USD (when E-02 logged cost)

# COMMAND ----------

def is_pareto_optimal(scores, costs):
    """Return mask of Pareto-optimal points (maximize score, minimize cost)."""
    n = len(scores)
    optimal = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if scores[j] >= scores[i] and costs[j] <= costs[i] and (scores[j] > scores[i] or costs[j] < costs[i]):
                optimal[i] = False
                break
    return optimal


_synth = ["error", "latency_ms_mean", "token_count_mean", "estimated_cost_usd_mean", "quality_per_1k_tokens"]
scorer_rows = df[~df["scorer"].isin(_synth)]
latency_rows = df[df["scorer"] == "latency_ms_mean"]
token_rows = df[df["scorer"] == "token_count_mean"]
cost_rows = df[df["scorer"] == "estimated_cost_usd_mean"]

correctness_by_approach = scorer_rows[scorer_rows["scorer"].str.contains("Correctness", case=False, na=False)].groupby("approach")["score"].mean()
latency_by_approach = latency_rows.groupby("approach")["score"].mean()
token_by_approach = token_rows.groupby("approach")["score"].mean()

pareto_df = pd.DataFrame({
    "correctness": correctness_by_approach,
    "latency_ms": latency_by_approach,
    "token_count": token_by_approach,
})
if not cost_rows.empty:
    cost_by_approach = cost_rows.groupby("approach")["score"].mean()
    pareto_df = pareto_df.join(cost_by_approach.rename("estimated_cost_usd"), how="left")

pareto_df = pareto_df.dropna(subset=["correctness", "latency_ms", "token_count"])

if len(pareto_df) > 1:
    ncols = 3 if "estimated_cost_usd" in pareto_df.columns and pareto_df["estimated_cost_usd"].notna().any() else 2
    fig, axes = plt.subplots(1, ncols, figsize=(8 * ncols, 7))
    if ncols == 2:
        axes = [axes[0], axes[1]]

    pareto_mask_lat = is_pareto_optimal(pareto_df["correctness"].values, pareto_df["latency_ms"].values)
    for i, (idx, row) in enumerate(pareto_df.iterrows()):
        marker = "*" if pareto_mask_lat[i] else "o"
        s = 140 if pareto_mask_lat[i] else 70
        axes[0].scatter(row["latency_ms"], row["correctness"], s=s, marker=marker, zorder=3)
        axes[0].annotate(idx, (row["latency_ms"], row["correctness"]),
                          textcoords="offset points", xytext=(5, 5), fontsize=8)
    axes[0].set_xlabel("Mean Latency (ms) — lower is better")
    axes[0].set_ylabel("Mean Correctness — higher is better")
    axes[0].set_title("Pareto: Correctness vs. Latency")

    pareto_mask_tok = is_pareto_optimal(pareto_df["correctness"].values, pareto_df["token_count"].values)
    for i, (idx, row) in enumerate(pareto_df.iterrows()):
        marker = "*" if pareto_mask_tok[i] else "o"
        s = 140 if pareto_mask_tok[i] else 70
        axes[1].scatter(row["token_count"], row["correctness"], s=s, marker=marker, zorder=3)
        axes[1].annotate(idx, (row["token_count"], row["correctness"]),
                          textcoords="offset points", xytext=(5, 5), fontsize=8)
    axes[1].set_xlabel("Mean Token Count — lower is better")
    axes[1].set_ylabel("Mean Correctness — higher is better")
    axes[1].set_title("Pareto: Correctness vs. Tokens")

    if ncols == 3:
        cost_vals = pareto_df["estimated_cost_usd"].fillna(0.0).astype(float)
        pareto_mask_cost = is_pareto_optimal(pareto_df["correctness"].values, cost_vals.values)
        for i, (idx, row) in enumerate(pareto_df.iterrows()):
            marker = "*" if pareto_mask_cost[i] else "o"
            s = 140 if pareto_mask_cost[i] else 70
            cx = float(cost_vals.loc[idx])
            axes[2].scatter(cx, row["correctness"], s=s, marker=marker, zorder=3)
            axes[2].annotate(idx, (cx, row["correctness"]),
                              textcoords="offset points", xytext=(5, 5), fontsize=8)
        axes[2].set_xlabel("Mean Estimated Cost (USD) — lower is better")
        axes[2].set_ylabel("Mean Correctness — higher is better")
        axes[2].set_title("Pareto: Correctness vs. Estimated Cost")

    plt.tight_layout()
    display(fig)
    plt.close(fig)
else:
    print("Need latency/token data from multiple approaches. Run E-02 with the updated pipeline.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 4: Per-tier correctness breakdown (real data)

# COMMAND ----------

tier_correctness = scorer_rows[
    scorer_rows["scorer"].str.contains("Correctness", case=False, na=False)
    & (scorer_rows["tier"] != "all")
]

if not tier_correctness.empty:
    tier_pivot = tier_correctness.pivot_table(index="approach", columns="tier", values="score", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(14, 6))
    tier_pivot.plot(kind="bar", ax=ax)
    ax.set_xlabel("Approach")
    ax.set_ylabel("Mean Correctness")
    ax.set_title("AgentBench: Correctness by Tier (L1-L4)")
    ax.legend(title="Tier")
    plt.tight_layout()
    display(fig)
    plt.close(fig)
else:
    print("No per-tier correctness data found. Per-tier results require the updated E-02 pipeline.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 5: Quality efficiency (correctness per 1K tokens)

# COMMAND ----------

eff_rows = df[df["scorer"] == "quality_per_1k_tokens"]
if not eff_rows.empty:
    eff_by_approach = eff_rows.groupby("approach")["score"].mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    eff_by_approach.plot(kind="barh", ax=ax)
    ax.set_xlabel("Correctness per 1K Tokens (higher = more efficient)")
    ax.set_title("AgentBench: Quality Efficiency by Approach")
    for i, v in enumerate(eff_by_approach.values):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    display(fig)
    plt.close(fig)
else:
    print("No quality_per_1k_tokens data. Run E-02 with token counting enabled.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Chart 6: Factual accuracy vs Correctness

# COMMAND ----------

factual_rows = df[df["scorer"].str.contains("factual_accuracy", case=False, na=False) & (df["tier"] == "all")]
if not factual_rows.empty:
    factual_by_approach = factual_rows.groupby("approach")["score"].mean()
    compare_df = pd.DataFrame({
        "correctness": correctness_by_approach,
        "factual_accuracy": factual_by_approach,
    }).dropna()
    if len(compare_df) > 1:
        fig, ax = plt.subplots(figsize=(10, 8))
        for idx, row in compare_df.iterrows():
            ax.scatter(row["correctness"], row["factual_accuracy"], s=100, zorder=3)
            ax.annotate(idx, (row["correctness"], row["factual_accuracy"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=9)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="y=x (perfect calibration)")
        ax.set_xlabel("Correctness (LLM judge, structural)")
        ax.set_ylabel("Factual Accuracy (ground truth SQL verified)")
        ax.set_title("Correctness vs Factual Accuracy: Detecting Judge Leniency")
        ax.legend()
        plt.tight_layout()
        display(fig)
        plt.close(fig)
else:
    print("No factual_accuracy scorer data yet. Run E-02 with the factual_accuracy scorer enabled.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### What to notice
# MAGIC
# MAGIC Expert insight: **Non-stationary benchmarks.** If `benchmark_results` mixes runs from different dataset versions, Pareto points are **incomparable**. Always filter `WHERE dataset_version = ?` and annotate plots. Similarly, **latency** without **concurrency level** is meaningless -- document whether runs were sequential.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 3: Failure Mode Demo
# MAGIC
# MAGIC **Scenario: Simpson's paradox.** Overall leaderboard ranks approach A above B, but on the **hybrid** subset B wins. Demo an aggregate chart that hides the reversal, then a **cohort-split** table that exposes it -- arguing for stratified deployment or router improvements.

# COMMAND ----------

synth = pd.DataFrame([
    {"approach": "Router_A", "tier": "L1", "scorer": "Correctness", "score": 4.2},
    {"approach": "Router_A", "tier": "L2", "scorer": "Correctness", "score": 3.8},
    {"approach": "Router_A", "tier": "L3", "scorer": "Correctness", "score": 3.5},
    {"approach": "Router_A", "tier": "L4", "scorer": "Correctness", "score": 2.1},
    {"approach": "MAS_B",    "tier": "L1", "scorer": "Correctness", "score": 3.0},
    {"approach": "MAS_B",    "tier": "L2", "scorer": "Correctness", "score": 3.2},
    {"approach": "MAS_B",    "tier": "L3", "scorer": "Correctness", "score": 3.8},
    {"approach": "MAS_B",    "tier": "L4", "scorer": "Correctness", "score": 4.5},
])

overall = synth.groupby("approach")["score"].mean()
by_tier = synth.pivot_table(index="approach", columns="tier", values="score")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

overall.sort_values().plot(kind="barh", ax=axes[0], title="Overall Mean (Simpson's Trap)")
axes[0].set_xlabel("Mean Correctness")
for i, v in enumerate(overall.sort_values().values):
    axes[0].text(v + 0.02, i, f"{v:.2f}", va="center")

by_tier.T.plot(kind="bar", ax=axes[1], title="By Tier (Paradox Revealed)")
axes[1].set_xlabel("Tier")
axes[1].set_ylabel("Correctness")
axes[1].legend(title="Approach")

plt.tight_layout()
display(fig)
plt.close(fig)

print("Simpson's paradox: Router_A wins overall but MAS_B dominates on L4 (hybrid multi-hop).")
print("The aggregate hides that Router_A's advantage comes from easy L1/L2 questions.")
print("Takeaway: always stratify by tier before choosing an architecture.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 4: Validation and Export
# MAGIC
# MAGIC Run consistency checks, export a summary JSON artifact to MLflow, and print pass/fail.

# COMMAND ----------

import json
import mlflow

row_count = len(df)
null_rates = df.isnull().mean().to_dict()
unique_approaches = sorted(df["approach"].unique().tolist())
unique_scorers = sorted(df["scorer"].unique().tolist())
dup_count = df.duplicated(subset=["approach", "tier", "scorer", "run_id"]).sum()

checks = {
    "row_count": row_count,
    "row_count_ok": row_count > 0,
    "null_rate_score": null_rates.get("score", 0),
    "null_rate_ok": null_rates.get("score", 0) < 0.05,
    "duplicate_rows": int(dup_count),
    "duplicates_ok": dup_count == 0,
    "unique_approaches": unique_approaches,
    "unique_scorers": unique_scorers,
}

all_ok = all(checks.get(k, False) for k in ["row_count_ok", "null_rate_ok", "duplicates_ok"])
checks["all_checks_passed"] = all_ok

summary_json = json.dumps(checks, indent=2, default=str)
print(summary_json)

from databricks.sdk import WorkspaceClient

_mlflow_parent = f"/Shared/{catalog}/agentbench"
WorkspaceClient().workspace.mkdirs(_mlflow_parent)

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(f"{_mlflow_parent}/E03_analysis")
with mlflow.start_run(run_name="E03_validation"):
    mlflow.log_text(summary_json, "benchmark_validation_summary.json")
    mlflow.log_param("row_count", row_count)
    mlflow.log_param("num_approaches", len(unique_approaches))
    mlflow.log_param("all_checks_passed", all_ok)

print(f"\nValidation: {'PASSED' if all_ok else 'FAILED'}")
