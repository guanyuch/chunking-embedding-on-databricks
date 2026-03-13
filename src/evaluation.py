"""
Evaluation metrics for retrieval quality.
Computes Hit Rate, Recall@k, MRR, and NDCG from retrieval results.
"""

import math
from typing import Optional

import numpy as np


def hit_rate(retrieved_ids: list[list[str]], relevant_ids: list[list[str]]) -> float:
    """
    Fraction of queries where at least one relevant document appears in retrieved results.

    Args:
        retrieved_ids: For each query, the list of retrieved document IDs (ordered by rank).
        relevant_ids: For each query, the list of ground-truth relevant document IDs.
    """
    hits = 0
    for ret, rel in zip(retrieved_ids, relevant_ids):
        rel_set = set(rel)
        if any(r in rel_set for r in ret):
            hits += 1
    return hits / len(retrieved_ids) if retrieved_ids else 0.0


def recall_at_k(
    retrieved_ids: list[list[str]], relevant_ids: list[list[str]], k: int = 5
) -> float:
    """
    Average fraction of relevant documents found in top-k results.
    """
    scores = []
    for ret, rel in zip(retrieved_ids, relevant_ids):
        rel_set = set(rel)
        top_k = ret[:k]
        found = sum(1 for r in top_k if r in rel_set)
        scores.append(found / len(rel_set) if rel_set else 0.0)
    return np.mean(scores) if scores else 0.0


def mrr(retrieved_ids: list[list[str]], relevant_ids: list[list[str]]) -> float:
    """
    Mean Reciprocal Rank: average of 1/rank for the first relevant result.
    """
    rr_scores = []
    for ret, rel in zip(retrieved_ids, relevant_ids):
        rel_set = set(rel)
        rr = 0.0
        for rank, doc_id in enumerate(ret, start=1):
            if doc_id in rel_set:
                rr = 1.0 / rank
                break
        rr_scores.append(rr)
    return np.mean(rr_scores) if rr_scores else 0.0


def ndcg_at_k(
    retrieved_ids: list[list[str]], relevant_ids: list[list[str]], k: int = 5
) -> float:
    """
    Normalized Discounted Cumulative Gain at k.
    Uses binary relevance (1 if relevant, 0 otherwise).
    """
    ndcg_scores = []
    for ret, rel in zip(retrieved_ids, relevant_ids):
        rel_set = set(rel)
        top_k = ret[:k]

        # DCG
        dcg = sum(
            (1.0 if doc_id in rel_set else 0.0) / math.log2(rank + 2)
            for rank, doc_id in enumerate(top_k)
        )

        # Ideal DCG: all relevant docs at the top
        ideal_relevant = min(len(rel_set), k)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_relevant))

        ndcg_scores.append(dcg / idcg if idcg > 0 else 0.0)
    return np.mean(ndcg_scores) if ndcg_scores else 0.0


def compute_all_metrics(
    retrieved_ids: list[list[str]],
    relevant_ids: list[list[str]],
    k_values: list[int] = None,
) -> dict:
    """Compute all retrieval metrics at multiple k values."""
    if k_values is None:
        k_values = [1, 3, 5, 10]

    metrics = {
        "hit_rate": hit_rate(retrieved_ids, relevant_ids),
        "mrr": mrr(retrieved_ids, relevant_ids),
    }
    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, relevant_ids, k)

    return metrics
