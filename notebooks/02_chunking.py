# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Chunking: Apply All Strategies
# MAGIC
# MAGIC Applies each chunking strategy from the config to the source documents
# MAGIC and writes the results to a unified chunks Delta table.

# COMMAND ----------

# MAGIC %pip install langchain langchain-community langchain-text-splitters langchain-experimental tiktoken
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import sys
sys.path.insert(0, "/Workspace/Repos/chunking-embedding/src")

from config import (
    CATALOG, SCHEMA, SOURCE_TABLE, CHUNKS_TABLE, CHUNKING_STRATEGIES,
)
from chunking import apply_chunking

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load source documents

# COMMAND ----------

import pyspark.sql.functions as F

source_df = spark.table(SOURCE_TABLE)
docs = source_df.select("doc_id", "text").collect()
print(f"Loaded {len(docs)} source documents")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Apply all chunking strategies

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, StringType, IntegerType

all_chunks = []

for strategy_name, strategy_config in CHUNKING_STRATEGIES.items():
    print(f"\n{'='*60}")
    print(f"Applying strategy: {strategy_name}")
    print(f"Config: {strategy_config}")

    strategy_chunks = []
    for row in docs:
        try:
            chunks = apply_chunking(row.text, row.doc_id, strategy_config)
            for chunk in chunks:
                chunk["strategy"] = strategy_name
            strategy_chunks.extend(chunks)
        except Exception as e:
            print(f"  Error chunking doc {row.doc_id}: {e}")

    print(f"  Generated {len(strategy_chunks)} chunks")
    all_chunks.extend(strategy_chunks)

print(f"\nTotal chunks across all strategies: {len(all_chunks)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write chunks to Delta table

# COMMAND ----------

import pandas as pd

chunks_pdf = pd.DataFrame(all_chunks)
# Add a unique chunk_id
chunks_pdf["chunk_id"] = [f"{row['strategy']}_{row['doc_id']}_{row['chunk_index']}" for _, row in chunks_pdf.iterrows()]

chunks_df = spark.createDataFrame(chunks_pdf)
chunks_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(CHUNKS_TABLE)

print(f"Wrote {chunks_df.count()} chunks to {CHUNKS_TABLE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Chunk statistics

# COMMAND ----------

import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

stats_df = spark.table(CHUNKS_TABLE)

# Register UDF for token counting
@F.udf("int")
def count_tokens(text):
    if text is None:
        return 0
    return len(enc.encode(text))

stats_with_tokens = stats_df.withColumn("token_count", count_tokens(F.col("chunk_text")))

display(
    stats_with_tokens.groupBy("strategy")
    .agg(
        F.count("*").alias("num_chunks"),
        F.avg("token_count").alias("avg_tokens"),
        F.min("token_count").alias("min_tokens"),
        F.max("token_count").alias("max_tokens"),
        F.stddev("token_count").alias("std_tokens"),
    )
    .orderBy("strategy")
)
