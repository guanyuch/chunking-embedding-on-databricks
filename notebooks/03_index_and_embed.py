# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Create Vector Search Indexes
# MAGIC
# MAGIC For each (chunking_strategy × embedding_model) combination,
# MAGIC creates a Delta Sync Vector Search index with auto-embeddings.

# COMMAND ----------

# MAGIC %pip install databricks-vectorsearch
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import sys
sys.path.insert(0, "/Workspace/Repos/chunking-embedding/src")

from config import (
    CATALOG, SCHEMA, CHUNKS_TABLE, VS_ENDPOINT,
    EMBEDDING_MODELS, CHUNKING_STRATEGIES,
)
from vector_search import create_delta_sync_index, sync_index

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create per-strategy chunk tables
# MAGIC
# MAGIC Vector Search Delta Sync indexes require a dedicated source table.
# MAGIC We split the unified chunks table into per-strategy tables.

# COMMAND ----------

import pyspark.sql.functions as F

chunks_df = spark.table(CHUNKS_TABLE)
strategies = [row.strategy for row in chunks_df.select("strategy").distinct().collect()]
print(f"Strategies: {strategies}")

for strategy in strategies:
    table_name = f"{CATALOG}.{SCHEMA}.chunks_{strategy}"
    (
        chunks_df.filter(F.col("strategy") == strategy)
        .select("chunk_id", "doc_id", "chunk_index", "chunk_text")
        .write.mode("overwrite")
        .option("overwriteSchema", "true")
        .option("delta.enableChangeDataFeed", "true")
        .saveAsTable(table_name)
    )
    # Enable CDF on the table (required for Delta Sync)
    spark.sql(f"ALTER TABLE {table_name} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    count = spark.table(table_name).count()
    print(f"  {table_name}: {count} chunks")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Vector Search indexes for each combination

# COMMAND ----------

import time

created_indexes = []

for strategy in strategies:
    source_table = f"{CATALOG}.{SCHEMA}.chunks_{strategy}"

    for model_name, model_config in EMBEDDING_MODELS.items():
        index_name = f"{CATALOG}.{SCHEMA}.idx_{strategy}_{model_name}".replace("-", "_")
        print(f"\nCreating index: {index_name}")
        print(f"  Source: {source_table}")
        print(f"  Embedding: {model_config['endpoint']}")

        try:
            create_delta_sync_index(
                endpoint_name=VS_ENDPOINT,
                index_name=index_name,
                source_table=source_table,
                primary_key="chunk_id",
                embedding_source_column="chunk_text",
                embedding_model_endpoint=model_config["endpoint"],
            )
            created_indexes.append({
                "index_name": index_name,
                "strategy": strategy,
                "model": model_name,
                "endpoint": model_config["endpoint"],
            })
            print(f"  ✓ Index created/exists")
        except Exception as e:
            print(f"  ✗ Error: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary of created indexes

# COMMAND ----------

import pandas as pd

if created_indexes:
    display(pd.DataFrame(created_indexes))
else:
    print("No indexes were created.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Trigger sync on all indexes

# COMMAND ----------

for idx_info in created_indexes:
    try:
        sync_index(VS_ENDPOINT, idx_info["index_name"])
        print(f"Synced: {idx_info['index_name']}")
    except Exception as e:
        print(f"Sync error for {idx_info['index_name']}: {e}")

print("\nAll syncs triggered. Indexes will be ready in a few minutes.")
