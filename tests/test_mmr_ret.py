
import numpy as np
import pytest

from src.retrieval.mmr import select_mmr


def test_lambda_one_selects_by_relevance():
    query = np.array([1.0, 0.0])

    candidates = np.array([
        [0.8, 0.6],
        [0.9, np.sqrt(0.19)],
        [0.5, np.sqrt(0.75)],
    ])

    result = select_mmr(
        query_embedding=query,
        candidate_embeddings=candidates,
        n_results=2,
        lambda_mult=1.0,
    )

    assert result == [1, 0]


def test_mmr_prefers_less_redundant_candidate():
    query = np.array([1.0, 0.0, 0.0])

    candidates = np.array([
        [0.8, 0.6, 0.0],
        [0.79, np.sqrt(1 - 0.79**2), 0.0],
        [0.7, 0.0, np.sqrt(0.51)],
    ])

    result = select_mmr(
        query_embedding=query,
        candidate_embeddings=candidates,
        n_results=2,
        lambda_mult=0.5,
    )

    assert result == [0, 2]


def test_empty_candidates_return_empty_list():
    query = np.array([1.0, 0.0])
    candidates = np.empty((0, 2))

    result = select_mmr(query, candidates)

    assert result == []


def test_results_do_not_exceed_candidate_count():
    query = np.array([1.0, 0.0])

    candidates = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    result = select_mmr(
        query,
        candidates,
        n_results=5,
    )

    assert len(result) == 2


def test_invalid_n_results():
    query = np.array([1.0, 0.0])
    candidates = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        select_mmr(query, candidates, n_results=0)


@pytest.mark.parametrize("lambda_value", [-0.1, 1.1])
def test_invalid_lambda(lambda_value):
    query = np.array([1.0, 0.0])
    candidates = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        select_mmr(query, candidates, lambda_mult=lambda_value)


def test_incompatible_embedding_dimensions():
    query = np.array([1.0, 0.0])
    candidates = np.array([[1.0, 0.0, 0.0]])

    with pytest.raises(ValueError):
        select_mmr(query, candidates)


def test_query_embedding_must_be_one_dimensional():
    query = np.array([[1.0, 0.0]])
    candidates = np.array([[1.0, 0.0]])

    with pytest.raises(ValueError):
        select_mmr(query, candidates)


def test_candidate_embeddings_must_be_two_dimensional():
    query = np.array([1.0, 0.0])
    candidates = np.array([1.0, 0.0])

    with pytest.raises(ValueError):
        select_mmr(query, candidates)
