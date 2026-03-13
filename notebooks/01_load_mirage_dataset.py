# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Load MIRAGE Dataset
# MAGIC
# MAGIC Loads the MIRAGE medical RAG benchmark into Delta tables:
# MAGIC - Source documents (PubMed corpus)
# MAGIC - Evaluation queries with ground truth relevant documents

# COMMAND ----------

# MAGIC %pip install datasets
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import sys
sys.path.insert(0, "/Workspace/Repos/chunking-embedding/src")

from config import CATALOG, SCHEMA, SOURCE_TABLE, EVAL_TABLE

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load MIRAGE corpus and questions

# COMMAND ----------

from datasets import load_dataset

# Load the MIRAGE benchmark corpus
# The dataset contains medical QA pairs with reference documents from PubMed
mirage_corpus = load_dataset("Teddy-XiongGZ/MIRAGE-corpus", split="train")
mirage_qa = load_dataset("Teddy-XiongGZ/MIRAGE", split="test")

print(f"Corpus documents: {len(mirage_corpus)}")
print(f"QA pairs: {len(mirage_qa)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write corpus to Delta table

# COMMAND ----------

import pyspark.sql.functions as F
from pyspark.sql.types import StructType, StructField, StringType, LongType

# Convert corpus to Spark DataFrame
corpus_pdf = mirage_corpus.to_pandas()
corpus_df = spark.createDataFrame(corpus_pdf)

# Ensure we have doc_id and text columns
corpus_df = corpus_df.withColumn("doc_id", F.monotonically_increasing_id().cast("string"))

# Write to Delta
corpus_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(SOURCE_TABLE)

print(f"Wrote {corpus_df.count()} documents to {SOURCE_TABLE}")
display(spark.table(SOURCE_TABLE).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Write evaluation queries to Delta table

# COMMAND ----------

qa_pdf = mirage_qa.to_pandas()
qa_df = spark.createDataFrame(qa_pdf)

qa_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(EVAL_TABLE)

print(f"Wrote {qa_df.count()} evaluation queries to {EVAL_TABLE}")
display(spark.table(EVAL_TABLE).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verify data

# COMMAND ----------

print("Source documents schema:")
spark.table(SOURCE_TABLE).printSchema()
print(f"\nTotal documents: {spark.table(SOURCE_TABLE).count()}")

print("\nEvaluation queries schema:")
spark.table(EVAL_TABLE).printSchema()
print(f"\nTotal queries: {spark.table(EVAL_TABLE).count()}")
