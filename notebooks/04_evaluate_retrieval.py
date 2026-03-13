# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Evaluate Retrieval Quality
# MAGIC
# MAGIC Queries each Vector Search index with the evaluation dataset and
# MAGIC computes Hit Rate, Recall@k, MRR, and NDCG. Results logged to MLflow.

# COMMAND ----------

# MAGIC %pip install databricks-vectorsearch mlflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import sys
sys.path.insert(0, "/Workspace/Repos/chunking-embedding/src")

from config import (
    CATALOG, SCHEMA, EVAL_TABLE, VS_ENDPOINT,
    EMBEDDING_MODELS, CHUNKING_STRATEGIES, RETRIEVAL_STRATEGIES,
    TOP_K_VALUES, MLFLOW_EXPERIMENT, RESULTS_TABLE,
)
from evaluation import compute_all_metrics
from vector_search import query_index

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load evaluation queries

# COMMAND ----------

import pyspark.sql.functions as F

eval_df = spark.table(EVAL_TABLE).toPandas()
print(f"Loaded {len(eval_df)} evaluation queries")

# Inspect columns to determine query and relevant doc fields
print(f"Columns: {list(eval_df.columns)}")
display(eval_df.head(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define evaluation runner

# COMMAND ----------

import mlflow
import time
import pandas as pd
from typing import Optional

mlflow.set_experiment(MLFLOW_EXPERIMENT)


def evaluate_index(
    index_name: str,
    strategy: str,
    model_name: str,
    retrieval_strategy: str,
    retrieval_config: dict,
    queries: list[str],
    relevant_doc_ids: list[list[str]],
) -> dict:
    """
    Query an index with all evaluation queries and compute metrics.
    """
    query_type = retrieval_config.get("query_type", "ANN")
    num_results = retrieval_config.get("num_results", 5)

    retrieved_ids_all = []
    latencies = []

    for query in queries:
        start = time.time()
        try:
            results = query_index(
                endpoint_name=VS_ENDPOINT,
                index_name=index_name,
                query_text=query,
                columns=["chunk_id", "doc_id", "chunk_text"],
                num_results=num_results,
                query_type=query_type,
            )
            # Extract doc_ids from results
            result_rows = results.get("result", {}).get("data_array", [])
            doc_ids = [row[1] for row in result_rows]  # doc_id column
            retrieved_ids_all.append(doc_ids)
        except Exception as e:
            print(f"  Query error: {e}")
            retrieved_ids_all.append([])

        latencies.append(time.time() - start)

    # Compute metrics
    max_k = max(TOP_K_VALUES)
    # Pad retrieved IDs to max_k for consistent evaluation
    padded_retrieved = [ids[:max_k] for ids in retrieved_ids_all]

    metrics = compute_all_metrics(padded_retrieved, relevant_doc_ids, TOP_K_VALUES)
    metrics["avg_latency_ms"] = sum(latencies) / len(latencies) * 1000
    metrics["p95_latency_ms"] = sorted(latencies)[int(len(latencies) * 0.95)] * 1000
    metrics["total_queries"] = len(queries)

    return metrics

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run evaluation across all combinations

# COMMAND ----------

# Extract queries and relevant doc IDs from eval dataset
# Adjust column names based on actual MIRAGE schema
query_column = "question"  # Update if different
relevant_column = "relevant_doc_ids"  # Update if different

queries = eval_df[query_column].tolist()

# Parse relevant doc IDs (may be stored as string lists)
import ast

def parse_relevant_ids(val):
    if isinstance(val, list):
        return [str(v) for v in val]
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            return [str(v) for v in parsed] if isinstance(parsed, list) else [str(parsed)]
        except (ValueError, SyntaxError):
            return [str(val)]
    return [str(val)]

relevant_ids = [parse_relevant_ids(row) for row in eval_df[relevant_column]]

print(f"Queries: {len(queries)}")
print(f"Sample query: {queries[0][:100]}...")
print(f"Sample relevant IDs: {relevant_ids[0][:5]}")

# COMMAND ----------

all_results = []

strategies = list(CHUNKING_STRATEGIES.keys())

for strategy in strategies:
    for model_name in EMBEDDING_MODELS:
        index_name = f"{CATALOG}.{SCHEMA}.idx_{strategy}_{model_name}".replace("-", "_")

        for ret_name, ret_config in RETRIEVAL_STRATEGIES.items():
            run_name = f"{strategy}__{model_name}__{ret_name}"
            print(f"\n{'='*60}")
            print(f"Evaluating: {run_name}")

            with mlflow.start_run(run_name=run_name) as run:
                # Log parameters
                mlflow.log_params({
                    "chunking_strategy": strategy,
                    "embedding_model": model_name,
                    "retrieval_strategy": ret_name,
                    "query_type": ret_config.get("query_type", "ANN"),
                    "num_results": ret_config.get("num_results", 5),
                    **CHUNKING_STRATEGIES[strategy],
                })

                try:
                    metrics = evaluate_index(
                        index_name=index_name,
                        strategy=strategy,
                        model_name=model_name,
                        retrieval_strategy=ret_name,
                        retrieval_config=ret_config,
                        queries=queries,
                        relevant_doc_ids=relevant_ids,
                    )

                    # Log metrics
                    mlflow.log_metrics(metrics)

                    result = {
                        "run_id": run.info.run_id,
                        "strategy": strategy,
                        "model": model_name,
                        "retrieval": ret_name,
                        **metrics,
                    }
                    all_results.append(result)

                    print(f"  Hit Rate: {metrics['hit_rate']:.3f}")
                    print(f"  MRR:      {metrics['mrr']:.3f}")
                    print(f"  Recall@5: {metrics.get('recall@5', 0):.3f}")
                    print(f"  NDCG@5:   {metrics.get('ndcg@5', 0):.3f}")
                    print(f"  Avg latency: {metrics['avg_latency_ms']:.1f}ms")

                except Exception as e:
                    print(f"  ERROR: {e}")
                    mlflow.log_param("error", str(e)[:250])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save results to Delta table

# COMMAND ----------

if all_results:
    results_pdf = pd.DataFrame(all_results)
    results_df = spark.createDataFrame(results_pdf)
    results_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(RESULTS_TABLE)
    print(f"Saved {len(all_results)} results to {RESULTS_TABLE}")
    display(results_df.orderBy(F.col("hit_rate").desc()))
else:
    print("No results to save.")
