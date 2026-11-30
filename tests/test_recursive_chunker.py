
import pytest

from src.ingestion.recursive_chunker import (
    split_text_recursive,
    recursive_chunk_page,
)
from src.ingestion.schemas import PageRecord


def test_recursive_chunking_preserves_paragraphs():
    text = "First paragraph.\n\nSecond paragraph."

    chunks = split_text_recursive(text, chunk_size=25)

    # assert chunks == [
    #     "First paragraph.",
    #     "Second paragraph.",
    # ]
    assert chunks == [
    "First paragraph.\n\n",
    "Second paragraph.",]


def test_recursive_chunking_splits_long_paragraph():
    text = "First sentence. Second sentence. Third sentence."

    chunks = split_text_recursive(text, chunk_size=25)

    assert all(len(chunk) <= 25 for chunk in chunks)
    
    assert len(chunks) > 1


def test_recursive_chunking_handles_empty_text():
    assert split_text_recursive("", chunk_size=100) == []


def test_recursive_chunking_handles_short_text():
    text = "Short paragraph."

    assert split_text_recursive(text, 100) == [text]


def test_recursive_chunking_validates_chunk_size():
    with pytest.raises(ValueError):
        recursive_chunk_page(
            PageRecord(
                document_name="sample.pdf",
                document_id="test-document-id",
                document_type="pdf",
                page_number=1,
                raw_content="Example",
                cleaned_content="Example",
            ),
            chunk_size=0,
        )


def test_recursive_chunk_page_preserves_source_offsets():
    page = PageRecord(
        document_name="sample.pdf",
        document_id="test-document-id",
        document_type="pdf",
        page_number=1,
        raw_content="First paragraph.\n\nSecond paragraph.",
        cleaned_content="First paragraph.\n\nSecond paragraph.",
    )

    chunks = recursive_chunk_page(page, chunk_size=25)

    for chunk in chunks:
        original_text = page.cleaned_content[
            chunk.start_char:chunk.end_char
        ]
        assert chunk.content == original_text
        assert all(chunk.document_id == page.document_id for chunk in chunks)

def test_recursive_chunking_preserves_all_original_text():
    text = (
        "First paragraph.\n\n"
        "Second paragraph.\n"
        "Third sentence. Fourth sentence."
    )

    chunks = split_text_recursive(text, chunk_size=25)

    assert "".join(chunks) == text


def test_recursive_chunks_respect_maximum_size():
    text = (
        "First paragraph.\n\n"
        "Second paragraph with more information.\n\n"
        "Third paragraph."
    )

    chunks = split_text_recursive(text, chunk_size=25)

    assert all(len(chunk) <= 25 for chunk in chunks)
    assert "".join(chunks) == text
    

