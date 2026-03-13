# Databricks notebook source
# MAGIC %md
# MAGIC # 05 — Analyze Results & Select Best Configuration
# MAGIC
# MAGIC Compares all chunking × embedding × retrieval combinations,
# MAGIC visualizes performance, and identifies the optimal configuration.

# COMMAND ----------

import sys
sys.path.insert(0, "/Workspace/Repos/chunking-embedding/src")

from config import CATALOG, SCHEMA, RESULTS_TABLE, MLFLOW_EXPERIMENT

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load results

# COMMAND ----------

import pyspark.sql.functions as F
import pandas as pd

results_df = spark.table(RESULTS_TABLE)
results_pdf = results_df.toPandas()
print(f"Total experiment runs: {len(results_pdf)}")
display(results_df.orderBy(F.col("hit_rate").desc()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Best configuration by each metric

# COMMAND ----------

key_metrics = ["hit_rate", "mrr", "recall@5", "ndcg@5"]

for metric in key_metrics:
    if metric in results_pdf.columns:
        best = results_pdf.loc[results_pdf[metric].idxmax()]
        print(f"\nBest {metric}: {best[metric]:.4f}")
        print(f"  Strategy:  {best['strategy']}")
        print(f"  Model:     {best['model']}")
        print(f"  Retrieval: {best['retrieval']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Heatmap: Chunking × Embedding performance

# COMMAND ----------

import matplotlib.pyplot as plt
import numpy as np

# Filter to ANN retrieval for clean comparison
ann_results = results_pdf[results_pdf["retrieval"] == "ann"]

if len(ann_results) > 0 and "hit_rate" in ann_results.columns:
    pivot = ann_results.pivot_table(
        values="hit_rate", index="strategy", columns="model", aggfunc="mean"
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, cmap="YlGn", aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    # Add values
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.values[i, j]:.3f}", ha="center", va="center", fontsize=10)

    plt.colorbar(im, label="Hit Rate")
    ax.set_title("Hit Rate: Chunking Strategy × Embedding Model (ANN)")
    ax.set_xlabel("Embedding Model")
    ax.set_ylabel("Chunking Strategy")
    plt.tight_layout()
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Impact of retrieval strategy

# COMMAND ----------

if len(results_pdf) > 0:
    # Group by retrieval strategy, averaging across chunk/embed combos
    ret_summary = results_pdf.groupby("retrieval")[key_metrics].mean().round(4)
    display(ret_summary)

    # Bar chart
    fig, axes = plt.subplots(1, len(key_metrics), figsize=(16, 4))
    for i, metric in enumerate(key_metrics):
        if metric in ret_summary.columns:
            ret_summary[metric].plot(kind="bar", ax=axes[i], title=metric, color=["#2196F3", "#4CAF50", "#FF9800"])
            axes[i].set_ylim(0, 1)
            axes[i].set_ylabel(metric)
    plt.tight_layout()
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Latency vs quality tradeoff

# COMMAND ----------

if len(results_pdf) > 0 and "avg_latency_ms" in results_pdf.columns:
    fig, ax = plt.subplots(figsize=(10, 6))

    for ret_name in results_pdf["retrieval"].unique():
        subset = results_pdf[results_pdf["retrieval"] == ret_name]
        ax.scatter(
            subset["avg_latency_ms"],
            subset["hit_rate"],
            label=ret_name,
            s=80,
            alpha=0.7,
        )
        for _, row in subset.iterrows():
            ax.annotate(
                f"{row['strategy']}\n{row['model']}",
                (row["avg_latency_ms"], row["hit_rate"]),
                fontsize=7,
                alpha=0.7,
            )

    ax.set_xlabel("Average Latency (ms)")
    ax.set_ylabel("Hit Rate")
    ax.set_title("Latency vs Hit Rate by Retrieval Strategy")
    ax.legend()
    plt.tight_layout()
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Recommendation

# COMMAND ----------

if len(results_pdf) > 0:
    # Score: weighted combination favoring hit_rate and MRR
    weights = {"hit_rate": 0.3, "mrr": 0.3, "recall@5": 0.2, "ndcg@5": 0.2}
    results_pdf["composite_score"] = sum(
        results_pdf[m] * w for m, w in weights.items() if m in results_pdf.columns
    )

    best = results_pdf.loc[results_pdf["composite_score"].idxmax()]
    print("=" * 60)
    print("RECOMMENDED CONFIGURATION")
    print("=" * 60)
    print(f"  Chunking Strategy:   {best['strategy']}")
    print(f"  Embedding Model:     {best['model']}")
    print(f"  Retrieval Strategy:  {best['retrieval']}")
    print(f"  Composite Score:     {best['composite_score']:.4f}")
    print(f"  Hit Rate:            {best['hit_rate']:.4f}")
    print(f"  MRR:                 {best['mrr']:.4f}")
    print(f"  Recall@5:            {best.get('recall@5', 'N/A')}")
    print(f"  NDCG@5:              {best.get('ndcg@5', 'N/A')}")
    print(f"  Avg Latency:         {best['avg_latency_ms']:.1f}ms")
