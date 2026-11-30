
import pytest

from src.retrieval.hybrid_retriever import reciprocal_rank_fusion


@pytest.fixture
def vector_results():
    return [
        {"chunk_id": "A", "content": "Chunk A"},
        {"chunk_id": "B", "content": "Chunk B"},
        {"chunk_id": "C", "content": "Chunk C"},
    ]


@pytest.fixture
def bm25_results():
    return [
        {"chunk_id": "C", "content": "Chunk C"},
        {"chunk_id": "A", "content": "Chunk A"},
        {"chunk_id": "D", "content": "Chunk D"},
    ]


def test_rrf_combines_rankings(vector_results, bm25_results):
    results = reciprocal_rank_fusion(
        vector_results,
        bm25_results,
        n_results=4,
    )

    assert [r["chunk_id"] for r in results] == [
        "A", "C", "B", "D"
    ]


def test_rrf_combines_scores(vector_results, bm25_results):
    results = reciprocal_rank_fusion(
        vector_results,
        bm25_results,
        n_results=4,
    )

    assert results[0]["rrf_score"] == pytest.approx(
        1 / 61 + 1 / 62
    )


def test_rrf_removes_duplicate_chunks(vector_results, bm25_results):
    results = reciprocal_rank_fusion(
        vector_results,
        bm25_results,
        n_results=4,
    )

    ids = [r["chunk_id"] for r in results]

    assert len(ids) == len(set(ids))


def test_rrf_respects_n_results(vector_results, bm25_results):
    results = reciprocal_rank_fusion(
        vector_results,
        bm25_results,
        n_results=2,
    )

    assert len(results) == 2


def test_rrf_rejects_invalid_n_results(vector_results, bm25_results):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            vector_results,
            bm25_results,
            n_results=0,
        )


def test_rrf_rejects_invalid_k(vector_results, bm25_results):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            vector_results,
            bm25_results,
            rrf_k=0,
        )


def test_rrf_handles_empty_results():
    results = reciprocal_rank_fusion([], [])

    assert results == []
