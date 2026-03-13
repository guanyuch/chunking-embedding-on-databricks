"""
Chunking strategies for the evaluation pipeline.
Each function takes a list of documents and returns chunked documents with metadata.
"""

from typing import Optional

import tiktoken
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


def _get_token_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    """Create a RecursiveCharacterTextSplitter that measures length in tokens."""
    enc = tiktoken.get_encoding("cl100k_base")
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=lambda text: len(enc.encode(text)),
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_recursive(text: str, doc_id: str, chunk_size: int = 512, chunk_overlap: int = 50) -> list[dict]:
    """Split text using RecursiveCharacterTextSplitter with token-based sizing."""
    splitter = _get_token_splitter(chunk_size, chunk_overlap)
    splits = splitter.split_text(text)
    return [
        {
            "doc_id": doc_id,
            "chunk_index": i,
            "chunk_text": chunk,
            "chunking_method": f"recursive_{chunk_size}",
        }
        for i, chunk in enumerate(splits)
    ]


def chunk_markdown_header(
    text: str, doc_id: str, chunk_size: int = 512, chunk_overlap: int = 50
) -> list[dict]:
    """Split markdown by headers first, then apply recursive splitting to each section."""
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    md_docs = md_splitter.split_text(text)

    # Further split large sections
    recursive_splitter = _get_token_splitter(chunk_size, chunk_overlap)
    chunks = []
    idx = 0
    for doc in md_docs:
        header_meta = " > ".join(
            v for k, v in sorted(doc.metadata.items()) if k.startswith("h")
        )
        sub_splits = recursive_splitter.split_text(doc.page_content)
        for sub in sub_splits:
            chunks.append(
                {
                    "doc_id": doc_id,
                    "chunk_index": idx,
                    "chunk_text": sub,
                    "chunking_method": "markdown_header",
                    "section_header": header_meta,
                }
            )
            idx += 1
    return chunks


def chunk_semantic(
    text: str,
    doc_id: str,
    embedding_endpoint: str = "databricks-gte-large-en",
    breakpoint_threshold_type: str = "percentile",
    breakpoint_threshold_amount: float = 95,
) -> list[dict]:
    """
    Split text using LangChain SemanticChunker.
    Requires a Databricks embedding endpoint for similarity computation.
    """
    from langchain_community.embeddings import DatabricksEmbeddings
    from langchain_experimental.text_splitter import SemanticChunker

    embeddings = DatabricksEmbeddings(endpoint=embedding_endpoint)
    chunker = SemanticChunker(
        embeddings,
        breakpoint_threshold_type=breakpoint_threshold_type,
        breakpoint_threshold_amount=breakpoint_threshold_amount,
    )
    splits = chunker.split_text(text)
    return [
        {
            "doc_id": doc_id,
            "chunk_index": i,
            "chunk_text": chunk,
            "chunking_method": "semantic",
        }
        for i, chunk in enumerate(splits)
    ]


def apply_chunking(text: str, doc_id: str, strategy: dict) -> list[dict]:
    """Dispatch to the appropriate chunking function based on strategy config."""
    method = strategy["method"]
    if method == "recursive":
        return chunk_recursive(
            text, doc_id,
            chunk_size=strategy.get("chunk_size", 512),
            chunk_overlap=strategy.get("chunk_overlap", 50),
        )
    elif method == "markdown_header":
        return chunk_markdown_header(
            text, doc_id,
            chunk_size=strategy.get("chunk_size", 512),
            chunk_overlap=strategy.get("chunk_overlap", 50),
        )
    elif method == "semantic":
        return chunk_semantic(
            text, doc_id,
            breakpoint_threshold_type=strategy.get("breakpoint_threshold_type", "percentile"),
            breakpoint_threshold_amount=strategy.get("breakpoint_threshold_amount", 95),
        )
    else:
        raise ValueError(f"Unknown chunking method: {method}")
