from unittest.mock import patch

from src.indexing.document_processor import process_document
from src.indexing.index_manager import DocumentCandidate


def test_process_document_chunks_all_pages(tmp_path):
    candidate = DocumentCandidate(
        file_path=tmp_path / "book.pdf",
        document_id="test-document-id",
        file_hash="test-hash",
    )

    fake_pages = [
        object(),
        object(),
    ]

    fake_chunks_page_1 = ["chunk-1", "chunk-2"]
    fake_chunks_page_2 = ["chunk-3"]

    with (
        patch(
            "src.indexing.document_processor.load_document",
            return_value=fake_pages,
        ) as mock_loader,
        patch(
            "src.indexing.document_processor.semantic_chunk_page",
            side_effect=[
                fake_chunks_page_1,
                fake_chunks_page_2,
            ],
        ) as mock_chunker,
    ):
        result = process_document(
            candidate=candidate,
            corpus_directory=tmp_path,
        )

    assert result.candidate == candidate
    assert result.page_count == 2
    assert result.chunks == [
        "chunk-1",
        "chunk-2",
        "chunk-3",
    ]

    mock_loader.assert_called_once_with(
        candidate.file_path,
        root_directory=tmp_path,
    )

    assert mock_chunker.call_count == 2


def test_process_document_propagates_loading_failure(tmp_path):
    candidate = DocumentCandidate(
        file_path=tmp_path / "book.pdf",
        document_id="test-document-id",
        file_hash="test-hash",
    )

    with patch(
        "src.indexing.document_processor.load_document",
        side_effect=ValueError("Unable to parse PDF"),
    ):
        try:
            process_document(candidate, tmp_path)
            assert False, "Expected ValueError"
        except ValueError as exc:
            assert str(exc) == "Unable to parse PDF"