"""
Embedding computation using Databricks Foundation Model APIs and Model Serving.
"""

from typing import Optional

import requests


def embed_texts_foundation(
    texts: list[str],
    endpoint: str = "databricks-gte-large-en",
    batch_size: int = 150,
) -> list[list[float]]:
    """
    Embed texts using a Databricks Foundation Model API endpoint.
    Uses the OpenAI-compatible client available in Databricks Runtime.
    """
    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = w.serving_endpoints.query(
            name=endpoint,
            input=batch,
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


def embed_texts_langchain(
    texts: list[str],
    endpoint: str = "databricks-gte-large-en",
) -> list[list[float]]:
    """Embed texts using LangChain DatabricksEmbeddings wrapper."""
    from langchain_community.embeddings import DatabricksEmbeddings

    embeddings_model = DatabricksEmbeddings(endpoint=endpoint)
    return embeddings_model.embed_documents(texts)


def embed_query(
    query: str,
    endpoint: str = "databricks-gte-large-en",
) -> list[float]:
    """Embed a single query text."""
    from langchain_community.embeddings import DatabricksEmbeddings

    embeddings_model = DatabricksEmbeddings(endpoint=endpoint)
    return embeddings_model.embed_query(query)
