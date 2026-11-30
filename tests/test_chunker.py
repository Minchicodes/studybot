
import pytest

from src.ingestion.chunker import chunk_page
from src.ingestion.schemas import PageRecord


@pytest.fixture
def sample_page():
    return PageRecord(
        document_id="test-document-id",
        document_name="sample.pdf",
        document_type="pdf",
        page_number=1,
        raw_content="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        cleaned_content="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        metadata={"extraction_method": "pymupdf"},
    )


def test_fixed_size_chunking(sample_page):
    chunks = chunk_page(sample_page, chunk_size=10)

    assert len(chunks) == 3
    assert chunks[0].content == "ABCDEFGHIJ"
    assert chunks[1].content == "KLMNOPQRST"
    assert chunks[2].content == "UVWXYZ"


def test_chunk_offsets(sample_page):
    chunks = chunk_page(sample_page, chunk_size=10)

    assert chunks[0].start_char == 0
    assert chunks[0].end_char == 10
    assert chunks[1].start_char == 10
    assert chunks[1].end_char == 20
    assert chunks[2].start_char == 20
    assert chunks[2].end_char == 26


def test_chunk_metadata(sample_page):
    chunks = chunk_page(sample_page, chunk_size=10)

    assert chunks[0].metadata["chunking_strategy"] == "fixed_size"
    assert chunks[0].metadata["chunk_size"] == 10
    assert chunks[0].metadata["source_metadata"]["extraction_method"] == "pymupdf"


def test_chunk_indices_are_sequential(sample_page):
    chunks = chunk_page(sample_page, chunk_size=10)

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]


def test_empty_page_returns_no_chunks(sample_page):
    empty_page = sample_page.model_copy(
        update={"cleaned_content": ""}
    )

    assert chunk_page(empty_page) == []


def test_invalid_chunk_size_raises_error(sample_page):
    with pytest.raises(ValueError):
        chunk_page(sample_page, chunk_size=0)


def test_overlap_must_be_smaller_than_chunk_size(sample_page):
    with pytest.raises(ValueError):
        chunk_page(
            sample_page,
            chunk_size=10,
            chunk_overlap=10,
        )


def test_negative_overlap_raises_error(sample_page):
    with pytest.raises(ValueError):
        chunk_page(
            sample_page,
            chunk_size=10,
            chunk_overlap=-1,
        )
