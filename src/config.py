"""
Configuration for the chunking & embedding evaluation pipeline.
All experiment parameters are centralized here.
"""

# -- Unity Catalog locations --------------------------------------------------
CATALOG = "chunking_eval"
SCHEMA = "rag_eval"
SOURCE_TABLE = f"{CATALOG}.{SCHEMA}.source_documents"
PARSED_TABLE = f"{CATALOG}.{SCHEMA}.parsed_documents"
CHUNKS_TABLE = f"{CATALOG}.{SCHEMA}.chunks"
EVAL_TABLE = f"{CATALOG}.{SCHEMA}.eval_golden"
RESULTS_TABLE = f"{CATALOG}.{SCHEMA}.eval_results"

# -- MLflow experiment ---------------------------------------------------------
MLFLOW_EXPERIMENT = "/Shared/chunking-embedding-eval"

# -- Vector Search -------------------------------------------------------------
VS_ENDPOINT = "chunking_eval_endpoint"

# -- Embedding models to test --------------------------------------------------
EMBEDDING_MODELS = {
    "gte-large-en": {
        "endpoint": "databricks-gte-large-en",
        "dimensions": 1024,
        "max_tokens": 8192,
        "type": "foundation_model",
    },
    "qwen3-embedding": {
        "endpoint": "databricks-qwen3-embedding-0-6b",
        "dimensions": 1024,
        "max_tokens": 32768,
        "type": "foundation_model",
    },
}

# -- Chunking strategies to test -----------------------------------------------
CHUNKING_STRATEGIES = {
    "recursive_256": {
        "method": "recursive",
        "chunk_size": 256,
        "chunk_overlap": 25,
    },
    "recursive_512": {
        "method": "recursive",
        "chunk_size": 512,
        "chunk_overlap": 50,
    },
    "recursive_1024": {
        "method": "recursive",
        "chunk_size": 1024,
        "chunk_overlap": 100,
    },
    "markdown_header": {
        "method": "markdown_header",
        "chunk_size": 512,
        "chunk_overlap": 50,
    },
    "semantic": {
        "method": "semantic",
        "breakpoint_threshold_type": "percentile",
        "breakpoint_threshold_amount": 95,
    },
}

# -- Retrieval strategies to test ----------------------------------------------
RETRIEVAL_STRATEGIES = {
    "ann": {"query_type": "ANN", "num_results": 5},
    "hybrid": {"query_type": "HYBRID", "num_results": 5},
    "hybrid_rerank": {"query_type": "HYBRID", "num_results": 20, "rerank": True},
}

# -- Evaluation parameters -----------------------------------------------------
TOP_K_VALUES = [1, 3, 5, 10]
