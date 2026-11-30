
import numpy as np
import pytest

from src.embeddings.embedding_generator import generate_embeddings


def test_generate_embeddings_returns_correct_shape():
    texts = [
        "Linear regression predicts continuous values.",
        "Classification predicts discrete categories.",
    ]

    embeddings = generate_embeddings(texts)

    assert embeddings.shape == (2, 384)


def test_generate_embeddings_returns_normalized_vectors():
    texts = [
        "Machine learning uses algorithms to learn patterns.",
        "Deep learning uses neural networks.",
    ]

    embeddings = generate_embeddings(texts)

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-6)


def test_generate_embeddings_returns_empty_array_for_empty_input():
    embeddings = generate_embeddings([])

    assert embeddings.shape == (0, 384)


def test_generate_embeddings_rejects_empty_strings():
    with pytest.raises(ValueError):
        generate_embeddings(["Linear regression", "  "])


def test_generate_embeddings_returns_numpy_array():
    embeddings = generate_embeddings(
        ["Natural language processing"]
    )

    assert isinstance(embeddings, np.ndarray)


def test_generate_embeddings_returns_float32():
    embeddings = generate_embeddings(
        ["Natural language processing"]
    )

    assert embeddings.dtype == np.float32
