
from pathlib import Path

import pytest

from src.ingestion.batch_loader import (
    discover_documents,
    load_documents_from_directory,
)
from src.ingestion.schemas import PageRecord


def make_page_record(document_name: str) -> PageRecord:
    return PageRecord(
        document_id="test-document-id",
        document_name=document_name,
        document_type="pdf",
        page_number=1,
        raw_content="Sample content",
        cleaned_content="Sample content",
        metadata={},
    )


def test_discover_documents_finds_supported_files(tmp_path):
    (tmp_path / "a.pdf").touch()
    (tmp_path / "b.pptx").touch()
    (tmp_path / "notes.txt").touch()

    documents = discover_documents(tmp_path)

    assert [path.name for path in documents] == [
        "a.pdf",
        "b.pptx",
    ]


def test_discover_documents_searches_nested_folders(tmp_path):
    nested = tmp_path / "subject" / "chapter"
    nested.mkdir(parents=True)

    (nested / "chapter1.pdf").touch()

    documents = discover_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].name == "chapter1.pdf"


def test_discover_documents_is_case_insensitive(tmp_path):
    (tmp_path / "document.PDF").touch()

    documents = discover_documents(tmp_path)

    assert len(documents) == 1


def test_discover_documents_returns_sorted_results(tmp_path):
    (tmp_path / "z.pdf").touch()
    (tmp_path / "a.pdf").touch()
    (tmp_path / "m.pdf").touch()

    documents = discover_documents(tmp_path)

    assert [path.name for path in documents] == [
        "a.pdf",
        "m.pdf",
        "z.pdf",
    ]


def test_discover_documents_raises_for_missing_directory(tmp_path):
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        discover_documents(missing)


def test_discover_documents_raises_for_file_path(tmp_path):
    file_path = tmp_path / "document.pdf"
    file_path.touch()

    with pytest.raises(NotADirectoryError):
        discover_documents(file_path)


def test_load_documents_from_directory(monkeypatch, tmp_path):
    (tmp_path / "a.pdf").touch()
    (tmp_path / "b.pdf").touch()

    def mock_load_document(file_path, root_directory = None):
        return [make_page_record(Path(file_path).name)]

    monkeypatch.setattr(
        "src.ingestion.batch_loader.load_document",
        mock_load_document,
    )

    result = load_documents_from_directory(tmp_path)

    assert len(result.pages) == 2
    assert len(result.successful_files) == 2
    assert len(result.failed_files) == 0


def test_batch_loader_continues_after_document_failure(
    monkeypatch,
    tmp_path,
):
    (tmp_path / "a.pdf").touch()
    (tmp_path / "b.pdf").touch()

    def mock_load_document(file_path, root_directory=None):
        if Path(file_path).name == "a.pdf":
            raise ValueError("Corrupted PDF")

        return [make_page_record("b.pdf")]

    monkeypatch.setattr(
        "src.ingestion.batch_loader.load_document",
        mock_load_document,
    )

    result = load_documents_from_directory(tmp_path)

    assert len(result.pages) == 1
    assert len(result.successful_files) == 1
    assert len(result.failed_files) == 1

    failed_path, error_message = result.failed_files[0]

    assert failed_path.name == "a.pdf"
    assert error_message == "Corrupted PDF"
