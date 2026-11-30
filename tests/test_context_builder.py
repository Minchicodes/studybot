
import pytest

from src.generation.context_builder import build_context


@pytest.fixture
def sample_chunks():
    return [
        {
            "chunk_id": "chunk-1",
            "content": "Regression predicts continuous values.",
            "metadata": {
                "document_name": "ML.pdf",
                "page_number": 2,
            },
        },
        {
            "chunk_id": "chunk-2",
            "content": "Linear regression uses a linear function.",
            "metadata": {
                "document_name": "ML.pdf",
                "page_number": 4,
            },
        },
    ]


def test_context_contains_source_information(sample_chunks):
    context = build_context(sample_chunks)

    assert "ML.pdf" in context
    assert "Page: 2" in context
    assert "Regression predicts continuous values." in context


def test_context_preserves_retrieval_order(sample_chunks):
    context = build_context(sample_chunks)

    first_position = context.index("Regression predicts")
    second_position = context.index("Linear regression")

    assert first_position < second_position


def test_empty_chunks_return_empty_context():
    assert build_context([]) == ""


def test_context_respects_maximum_length(sample_chunks):
    context = build_context(
        sample_chunks,
        max_context_chars=100,
    )

    assert len(context) <= 100


def test_invalid_context_limit_raises_error(sample_chunks):
    with pytest.raises(ValueError):
        build_context(sample_chunks, max_context_chars=0)
