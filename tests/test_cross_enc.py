
import numpy as np
import pytest

from src.retrieval import cross_encoder


def test_rerank_results_sorts_by_score(monkeypatch):
    candidates = [
        {"chunk_id": "A", "content": "First chunk"},
        {"chunk_id": "B", "content": "Second chunk"},
        {"chunk_id": "C", "content": "Third chunk"},
    ]

    class FakeCrossEncoder:
        def predict(self, pairs):
            return np.array([0.4, 0.9, 0.6])

    monkeypatch.setattr(
        cross_encoder,
        "get_cross_encoder",
        lambda: FakeCrossEncoder(),
    )

    results = cross_encoder.rerank_results(
        query="test query",
        candidates=candidates,
        top_n=3,
    )

    assert [r["chunk_id"] for r in results] == ["B", "C", "A"]
    assert results[0]["reranker_score"] == pytest.approx(0.9)


def test_rerank_results_limits_top_n(monkeypatch):
    candidates = [
        {"chunk_id": "A", "content": "First chunk"},
        {"chunk_id": "B", "content": "Second chunk"},
        {"chunk_id": "C", "content": "Third chunk"},
    ]

    class FakeCrossEncoder:
        def predict(self, pairs):
            return np.array([0.4, 0.9, 0.6])

    monkeypatch.setattr(
        cross_encoder,
        "get_cross_encoder",
        lambda: FakeCrossEncoder(),
    )

    results = cross_encoder.rerank_results(
        query="test query",
        candidates=candidates,
        top_n=2,
    )

    assert len(results) == 2
    assert [r["chunk_id"] for r in results] == ["B", "C"]


def test_rerank_results_adds_rank(monkeypatch):
    candidates = [
        {"chunk_id": "A", "content": "First chunk"},
        {"chunk_id": "B", "content": "Second chunk"},
    ]

    class FakeCrossEncoder:
        def predict(self, pairs):
            return np.array([0.3, 0.8])

    monkeypatch.setattr(
        cross_encoder,
        "get_cross_encoder",
        lambda: FakeCrossEncoder(),
    )

    results = cross_encoder.rerank_results(
        query="test query",
        candidates=candidates,
    )

    assert results[0]["rerank_rank"] == 1
    assert results[1]["rerank_rank"] == 2


def test_rerank_results_empty_candidates():
    results = cross_encoder.rerank_results(
        query="test query",
        candidates=[],
    )

    assert results == []


def test_rerank_results_rejects_empty_query():
    with pytest.raises(ValueError, match="Query cannot be empty"):
        cross_encoder.rerank_results(
            query=" ",
            candidates=[{"content": "Some content"}],
        )


def test_rerank_results_rejects_invalid_top_n():
    with pytest.raises(ValueError, match="top_n"):
        cross_encoder.rerank_results(
            query="test query",
            candidates=[{"content": "Some content"}],
            top_n=0,
        )
