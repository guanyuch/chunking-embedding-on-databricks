"""
Vector Search index management: create, sync, and query indexes.
"""

import time

from databricks.sdk import WorkspaceClient
from databricks.vector_search.client import VectorSearchClient


def get_or_create_endpoint(endpoint_name: str) -> None:
    """Create a Vector Search endpoint if it doesn't exist."""
    vsc = VectorSearchClient()
    try:
        vsc.get_endpoint(endpoint_name)
    except Exception:
        vsc.create_endpoint(name=endpoint_name, endpoint_type="STANDARD")
        _wait_for_endpoint(endpoint_name)


def _wait_for_endpoint(endpoint_name: str, timeout: int = 600) -> None:
    """Wait for a Vector Search endpoint to become ready."""
    vsc = VectorSearchClient()
    start = time.time()
    while time.time() - start < timeout:
        ep = vsc.get_endpoint(endpoint_name)
        status = ep.get("endpoint_status", {}).get("state", "")
        if status == "ONLINE":
            return
        time.sleep(10)
    raise TimeoutError(f"Endpoint {endpoint_name} did not become ONLINE within {timeout}s")


def create_delta_sync_index(
    endpoint_name: str,
    index_name: str,
    source_table: str,
    primary_key: str,
    embedding_source_column: str,
    embedding_model_endpoint: str,
    pipeline_type: str = "TRIGGERED",
) -> None:
    """
    Create a Delta Sync index with auto-computed embeddings.
    Databricks computes embeddings from the text column automatically.
    """
    vsc = VectorSearchClient()
    try:
        vsc.get_index(endpoint_name=endpoint_name, index_name=index_name)
        print(f"Index {index_name} already exists, skipping creation.")
        return
    except Exception:
        pass

    vsc.create_delta_sync_index(
        endpoint_name=endpoint_name,
        index_name=index_name,
        source_table_name=source_table,
        primary_key=primary_key,
        pipeline_type=pipeline_type,
        embedding_source_column=embedding_source_column,
        embedding_model_endpoint_name=embedding_model_endpoint,
    )
    _wait_for_index(endpoint_name, index_name)


def create_direct_access_index(
    endpoint_name: str,
    index_name: str,
    primary_key: str,
    embedding_dimension: int,
    schema: dict,
) -> None:
    """Create a Direct Access index where embeddings are pre-computed."""
    vsc = VectorSearchClient()
    try:
        vsc.get_index(endpoint_name=endpoint_name, index_name=index_name)
        print(f"Index {index_name} already exists, skipping creation.")
        return
    except Exception:
        pass

    vsc.create_direct_access_index(
        endpoint_name=endpoint_name,
        index_name=index_name,
        primary_key=primary_key,
        embedding_dimension=embedding_dimension,
        schema=schema,
    )
    _wait_for_index(endpoint_name, index_name)


def _wait_for_index(endpoint_name: str, index_name: str, timeout: int = 1200) -> None:
    """Wait for a Vector Search index to become ready."""
    vsc = VectorSearchClient()
    start = time.time()
    while time.time() - start < timeout:
        idx = vsc.get_index(endpoint_name=endpoint_name, index_name=index_name)
        status = idx.describe().get("status", {}).get("ready", False)
        if status:
            return
        time.sleep(15)
    raise TimeoutError(f"Index {index_name} not ready within {timeout}s")


def sync_index(endpoint_name: str, index_name: str) -> None:
    """Trigger a sync for a Delta Sync index."""
    vsc = VectorSearchClient()
    idx = vsc.get_index(endpoint_name=endpoint_name, index_name=index_name)
    idx.sync()


def query_index(
    endpoint_name: str,
    index_name: str,
    query_text: str = None,
    query_vector: list[float] = None,
    columns: list[str] = None,
    num_results: int = 5,
    filters: dict = None,
    query_type: str = "ANN",
) -> dict:
    """
    Query a Vector Search index.

    Args:
        query_type: "ANN", "HYBRID", or "FULL_TEXT"
    """
    vsc = VectorSearchClient()
    idx = vsc.get_index(endpoint_name=endpoint_name, index_name=index_name)

    kwargs = {"num_results": num_results, "query_type": query_type}
    if columns:
        kwargs["columns"] = columns
    if filters:
        kwargs["filters"] = filters
    if query_text:
        kwargs["query_text"] = query_text
    if query_vector:
        kwargs["query_vector"] = query_vector

    return idx.similarity_search(**kwargs)
