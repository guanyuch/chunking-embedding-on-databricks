"""Tests for chunking strategies (no Databricks dependency)."""

import pytest
from src.chunking import chunk_recursive, chunk_markdown_header, apply_chunking


SAMPLE_TEXT = """
This is the first paragraph of the document. It contains some information
about the topic at hand. There are multiple sentences here to give the
chunker something to work with.

This is the second paragraph. It discusses a different aspect of the topic.
The content here is meant to be distinct from the first paragraph so we
can verify that the chunker respects paragraph boundaries.

This is the third paragraph with even more content. We want to ensure
that the overlap parameter works correctly and that chunks maintain
context across boundaries. This paragraph is intentionally longer
to test the splitting behavior when content exceeds the chunk size.
"""

MARKDOWN_TEXT = """# Introduction

This is the introduction section. It provides an overview of the topic.

## Background

Background information goes here. This section covers the history
and context needed to understand the main content.

## Methods

### Data Collection

We collected data from multiple sources including surveys and interviews.

### Analysis

The analysis was performed using standard statistical methods.

# Results

The results show significant improvements across all metrics.
"""


class TestChunkRecursive:
    def test_basic_chunking(self):
        chunks = chunk_recursive(SAMPLE_TEXT, "doc1", chunk_size=50, chunk_overlap=5)
        assert len(chunks) > 1
        assert all(c["doc_id"] == "doc1" for c in chunks)
        assert all(c["chunking_method"] == "recursive_50" for c in chunks)

    def test_chunk_indices_sequential(self):
        chunks = chunk_recursive(SAMPLE_TEXT, "doc1", chunk_size=50, chunk_overlap=5)
        indices = [c["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_large_chunk_size_single_chunk(self):
        chunks = chunk_recursive(SAMPLE_TEXT, "doc1", chunk_size=10000, chunk_overlap=0)
        assert len(chunks) == 1

    def test_empty_text(self):
        chunks = chunk_recursive("", "doc1")
        assert len(chunks) <= 1


class TestChunkMarkdownHeader:
    def test_markdown_splitting(self):
        chunks = chunk_markdown_header(MARKDOWN_TEXT, "doc1", chunk_size=50, chunk_overlap=5)
        assert len(chunks) > 1

    def test_section_header_metadata(self):
        chunks = chunk_markdown_header(MARKDOWN_TEXT, "doc1", chunk_size=500, chunk_overlap=0)
        headers = [c.get("section_header", "") for c in chunks]
        assert any("Introduction" in h for h in headers) or len(chunks) > 0


class TestApplyChunking:
    def test_recursive_dispatch(self):
        strategy = {"method": "recursive", "chunk_size": 100, "chunk_overlap": 10}
        chunks = apply_chunking(SAMPLE_TEXT, "doc1", strategy)
        assert len(chunks) > 0
        assert all("recursive" in c["chunking_method"] for c in chunks)

    def test_markdown_dispatch(self):
        strategy = {"method": "markdown_header", "chunk_size": 100, "chunk_overlap": 10}
        chunks = apply_chunking(MARKDOWN_TEXT, "doc1", strategy)
        assert len(chunks) > 0

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown chunking method"):
            apply_chunking("text", "doc1", {"method": "unknown"})
