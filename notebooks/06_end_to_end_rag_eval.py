# Databricks notebook source
# MAGIC %md
# MAGIC # 06 — End-to-End RAG Evaluation with Mosaic AI Agent Evaluation
# MAGIC
# MAGIC Uses the best chunking/embedding/retrieval configuration from notebook 05
# MAGIC to build a full RAG chain and evaluate with Mosaic AI Agent Evaluation.

# COMMAND ----------

# MAGIC %pip install databricks-vectorsearch mlflow langchain langchain-community databricks-agents
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import sys
sys.path.insert(0, "/Workspace/Repos/chunking-embedding/src")

from config import CATALOG, SCHEMA, VS_ENDPOINT, EVAL_TABLE, MLFLOW_EXPERIMENT

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configure best combination
# MAGIC
# MAGIC Update these based on results from notebook 05.

# COMMAND ----------

# Best configuration — update after running 05_analyze_results
BEST_INDEX = f"{CATALOG}.{SCHEMA}.idx_recursive_512_gte_large_en"
BEST_MODEL_ENDPOINT = "databricks-gte-large-en"
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"  # For answer generation

# COMMAND ----------

# MAGIC %md
# MAGIC ## Build RAG chain

# COMMAND ----------

from langchain_community.chat_models import ChatDatabricks
from langchain_community.vectorstores import DatabricksVectorSearch
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from databricks.vector_search.client import VectorSearchClient

# Retriever
vsc = VectorSearchClient()
vs_index = vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=BEST_INDEX)

vectorstore = DatabricksVectorSearch(
    vs_index,
    text_column="chunk_text",
    columns=["chunk_id", "doc_id", "chunk_text"],
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5, "query_type": "HYBRID"})

# LLM
llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0.0)

# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful medical assistant. Answer the question based ONLY on the provided context.
If the context doesn't contain enough information, say "I don't have enough information to answer this question."

Context:
{context}"""),
    ("human", "{question}"),
])


def format_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# RAG chain
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Test
test_answer = rag_chain.invoke("What are the symptoms of diabetes?")
print(f"Test answer: {test_answer[:200]}...")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prepare evaluation dataset

# COMMAND ----------

import pandas as pd

eval_pdf = spark.table(EVAL_TABLE).toPandas()

# Build eval dataset for Mosaic AI Agent Evaluation
# Requires: request, expected_response (optional), expected_retrieved_context (optional)
eval_data = pd.DataFrame({
    "request": eval_pdf["question"],
    "expected_response": eval_pdf.get("answer", None),
})

# Sample for cost efficiency
eval_sample = eval_data.sample(n=min(100, len(eval_data)), random_state=42)
print(f"Evaluation sample size: {len(eval_sample)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run Mosaic AI Agent Evaluation

# COMMAND ----------

import mlflow

mlflow.set_experiment(MLFLOW_EXPERIMENT)

with mlflow.start_run(run_name="e2e_rag_eval"):
    mlflow.log_params({
        "index": BEST_INDEX,
        "llm": LLM_ENDPOINT,
        "retrieval_type": "HYBRID",
        "k": 5,
    })

    # Run evaluation using mlflow.evaluate with the RAG model
    def predict_fn(questions):
        """Batch prediction function for evaluation."""
        return [rag_chain.invoke(q) for q in questions["request"]]

    results = mlflow.evaluate(
        data=eval_sample,
        model=predict_fn,
        model_type="question-answering",
    )

    print("\nEvaluation Results:")
    print(results.metrics)
    display(results.tables["eval_results_table"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Alternative: RAGAS evaluation

# COMMAND ----------

from ragas import evaluate as ragas_evaluate
from ragas.metrics import (
    faithfulness,
    answer_correctness,
    context_precision,
    context_recall,
)
from datasets import Dataset

# Build RAGAS-compatible dataset
ragas_data = {
    "question": [],
    "answer": [],
    "contexts": [],
    "ground_truth": [],
}

for _, row in eval_sample.iterrows():
    question = row["request"]
    # Get retrieval results
    docs = retriever.invoke(question)
    answer = rag_chain.invoke(question)

    ragas_data["question"].append(question)
    ragas_data["answer"].append(answer)
    ragas_data["contexts"].append([doc.page_content for doc in docs])
    ragas_data["ground_truth"].append(row.get("expected_response", ""))

ragas_dataset = Dataset.from_dict(ragas_data)

ragas_results = ragas_evaluate(
    ragas_dataset,
    metrics=[faithfulness, answer_correctness, context_precision, context_recall],
)

print("\nRAGAS Results:")
print(ragas_results)

# Log to MLflow
with mlflow.start_run(run_name="e2e_ragas_eval"):
    for metric_name, score in ragas_results.items():
        if isinstance(score, (int, float)):
            mlflow.log_metric(f"ragas_{metric_name}", score)
