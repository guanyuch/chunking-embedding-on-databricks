# Databricks notebook source
# MAGIC %md
# MAGIC # 00 — Setup: Catalog, Schema, and Dependencies
# MAGIC
# MAGIC Creates the Unity Catalog resources and installs required packages.

# COMMAND ----------

# MAGIC %pip install langchain langchain-community langchain-text-splitters langchain-experimental \
# MAGIC   databricks-vectorsearch tiktoken ragas datasets unstructured
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import sys
sys.path.insert(0, "/Workspace/Repos/chunking-embedding/src")

from config import CATALOG, SCHEMA, VS_ENDPOINT, MLFLOW_EXPERIMENT

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Unity Catalog resources

# COMMAND ----------

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

print(f"Catalog: {CATALOG}")
print(f"Schema:  {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Vector Search endpoint

# COMMAND ----------

from src.vector_search import get_or_create_endpoint

get_or_create_endpoint(VS_ENDPOINT)
print(f"Vector Search endpoint: {VS_ENDPOINT}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Set up MLflow experiment

# COMMAND ----------

import mlflow

mlflow.set_experiment(MLFLOW_EXPERIMENT)
print(f"MLflow experiment: {MLFLOW_EXPERIMENT}")
