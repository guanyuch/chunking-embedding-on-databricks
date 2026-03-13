"""Tests for evaluation metrics (no Databricks dependency)."""

import pytest
from src.evaluation import hit_rate, recall_at_k, mrr, ndcg_at_k, compute_all_metrics


class TestHitRate:
    def test_perfect_hit_rate(self):
        retrieved = [["a", "b"], ["c", "d"]]
        relevant = [["a"], ["c"]]
        assert hit_rate(retrieved, relevant) == 1.0

    def test_zero_hit_rate(self):
        retrieved = [["a", "b"], ["c", "d"]]
        relevant = [["x"], ["y"]]
        assert hit_rate(retrieved, relevant) == 0.0

    def test_partial_hit_rate(self):
        retrieved = [["a", "b"], ["c", "d"]]
        relevant = [["a"], ["y"]]
        assert hit_rate(retrieved, relevant) == 0.5

    def test_empty(self):
        assert hit_rate([], []) == 0.0


class TestRecallAtK:
    def test_perfect_recall(self):
        retrieved = [["a", "b", "c"]]
        relevant = [["a", "b"]]
        assert recall_at_k(retrieved, relevant, k=3) == 1.0

    def test_partial_recall(self):
        retrieved = [["a", "x", "y"]]
        relevant = [["a", "b"]]
        assert recall_at_k(retrieved, relevant, k=3) == 0.5

    def test_k_limits_results(self):
        retrieved = [["x", "y", "a"]]
        relevant = [["a"]]
        assert recall_at_k(retrieved, relevant, k=2) == 0.0
        assert recall_at_k(retrieved, relevant, k=3) == 1.0


class TestMRR:
    def test_first_position(self):
        retrieved = [["a", "b"]]
        relevant = [["a"]]
        assert mrr(retrieved, relevant) == 1.0

    def test_second_position(self):
        retrieved = [["x", "a"]]
        relevant = [["a"]]
        assert mrr(retrieved, relevant) == 0.5

    def test_not_found(self):
        retrieved = [["x", "y"]]
        relevant = [["a"]]
        assert mrr(retrieved, relevant) == 0.0

    def test_average_across_queries(self):
        retrieved = [["a", "b"], ["x", "a"]]
        relevant = [["a"], ["a"]]
        assert mrr(retrieved, relevant) == 0.75


class TestNDCG:
    def test_perfect_ndcg(self):
        retrieved = [["a", "b"]]
        relevant = [["a", "b"]]
        assert ndcg_at_k(retrieved, relevant, k=2) == pytest.approx(1.0)

    def test_zero_ndcg(self):
        retrieved = [["x", "y"]]
        relevant = [["a"]]
        assert ndcg_at_k(retrieved, relevant, k=2) == 0.0

    def test_position_matters(self):
        # Relevant doc at position 1 should score higher than at position 2
        ret1 = [["a", "x"]]
        ret2 = [["x", "a"]]
        rel = [["a"]]
        assert ndcg_at_k(ret1, rel, k=2) > ndcg_at_k(ret2, rel, k=2)


class TestComputeAllMetrics:
    def test_returns_all_metrics(self):
        retrieved = [["a", "b", "c", "d", "e"]]
        relevant = [["a", "c"]]
        metrics = compute_all_metrics(retrieved, relevant, k_values=[1, 3, 5])
        assert "hit_rate" in metrics
        assert "mrr" in metrics
        assert "recall@1" in metrics
        assert "recall@3" in metrics
        assert "recall@5" in metrics
        assert "ndcg@1" in metrics
        assert "ndcg@3" in metrics
        assert "ndcg@5" in metrics
