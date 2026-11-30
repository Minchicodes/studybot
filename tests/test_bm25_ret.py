
import pytest

from src.ingestion.schemas import ChunkRecord
from src.retrieval.bm25_retriever import (
    tokenize,
    build_bm25_index,
    search_bm25,
)


@pytest.fixture
def sample_chunks():
    return [
        ChunkRecord(
            chunk_id="chunk-1",
            document_name="test.pdf",
            document_type="pdf",
            page_number=1,
            chunk_index=0,
            content="Gradient descent minimizes the error function.",
            start_char=0,
            end_char=47,
        ),
        ChunkRecord(
            chunk_id="chunk-2",
            document_name="test.pdf",
            document_type="pdf",
            page_number=2,
            chunk_index=0,
            content="Linear regression predicts continuous values.",
            start_char=0,
            end_char=47,
        ),
        ChunkRecord(
            chunk_id="chunk-3",
            document_name="test.pdf",
            document_type="pdf",
            page_number=3,
            chunk_index=0,
            content="Batch gradient descent updates model parameters.",
            start_char=0,
            end_char=49,
        ),
    ]


def test_tokenize_lowercases_and_removes_punctuation():
    assert tokenize("Gradient DESCENT!") == ["gradient", "descent"]


def test_build_bm25_index_rejects_empty_chunks():
    with pytest.raises(ValueError):
        build_bm25_index([])


def test_build_bm25_index_returns_index(sample_chunks):
    index = build_bm25_index(sample_chunks)
    assert index is not None


def test_search_bm25_returns_requested_number(sample_chunks):
    index = build_bm25_index(sample_chunks)

    results = search_bm25(
        query="gradient descent",
        chunks=sample_chunks,
        bm25_index=index,
        n_results=2,
    )

    assert len(results) == 2


def test_search_bm25_ranks_relevant_chunks_first(sample_chunks):
    index = build_bm25_index(sample_chunks)

    results = search_bm25(
        query="gradient descent",
        chunks=sample_chunks,
        bm25_index=index,
        n_results=3,
    )

    assert results[0]["chunk_id"] in {"chunk-1", "chunk-3"}


def test_search_bm25_returns_expected_fields(sample_chunks):
    index = build_bm25_index(sample_chunks)

    results = search_bm25(
        query="gradient descent",
        chunks=sample_chunks,
        bm25_index=index,
    )

    assert {
        "chunk_id",
        "content",
        "metadata",
        "bm25_score",
    }.issubset(results[0].keys())


def test_empty_query_raises_error(sample_chunks):
    index = build_bm25_index(sample_chunks)

    with pytest.raises(ValueError):
        search_bm25(
            query="   ",
            chunks=sample_chunks,
            bm25_index=index,
        )


def test_invalid_n_results_raises_error(sample_chunks):
    index = build_bm25_index(sample_chunks)

    with pytest.raises(ValueError):
        search_bm25(
            query="gradient descent",
            chunks=sample_chunks,
            bm25_index=index,
            n_results=0,
        )
