import pytest

from src.ingestion.document_identity import (
    calculate_file_hash,
    generate_document_id,
)
from src.ingestion.schemas import ManifestRecord
from src.indexing import index_manager


def create_manifest_record(file_path, root):
    document_id = generate_document_id(file_path, root)

    return ManifestRecord(
        document_id=document_id,
        document_name=file_path.name,
        relative_path=file_path.relative_to(root).as_posix(),
        file_hash=calculate_file_hash(file_path),
        document_type="pdf",
        chunk_count=10,
    )


def test_new_document_is_detected(tmp_path):
    root = tmp_path / "pdfs"
    root.mkdir()

    pdf = root / "book.pdf"
    pdf.write_text("New document content")

    plan = index_manager.plan_corpus_sync(
        root,
        manifest={},
    )

    assert len(plan.new_documents) == 1
    assert plan.new_documents[0].file_path == pdf
    assert plan.modified_documents == []
    assert plan.unchanged_documents == []
    assert plan.deleted_documents == []


def test_unchanged_document_is_detected(tmp_path):
    root = tmp_path / "pdfs"
    root.mkdir()

    pdf = root / "book.pdf"
    pdf.write_text("Original document content")

    record = create_manifest_record(pdf, root)

    plan = index_manager.plan_corpus_sync(
        root,
        manifest={record.document_id: record},
    )

    assert len(plan.unchanged_documents) == 1
    assert plan.new_documents == []
    assert plan.modified_documents == []
    assert plan.deleted_documents == []


def test_modified_document_is_detected(tmp_path):
    root = tmp_path / "pdfs"
    root.mkdir()

    pdf = root / "book.pdf"
    pdf.write_text("Original document content")

    record = create_manifest_record(pdf, root)

    # Simulate a new version of the same document.
    pdf.write_text("Updated document content")

    plan = index_manager.plan_corpus_sync(
        root,
        manifest={record.document_id: record},
    )

    assert len(plan.modified_documents) == 1
    assert plan.modified_documents[0].document_id == record.document_id
    assert plan.new_documents == []
    assert plan.unchanged_documents == []
    assert plan.deleted_documents == []


def test_deleted_document_is_detected(tmp_path):
    root = tmp_path / "pdfs"
    root.mkdir()

    pdf = root / "book.pdf"
    pdf.write_text("Document content")

    record = create_manifest_record(pdf, root)

    # Simulate removal from the corpus directory.
    pdf.unlink()

    plan = index_manager.plan_corpus_sync(
        root,
        manifest={record.document_id: record},
    )

    assert len(plan.deleted_documents) == 1
    assert plan.deleted_documents[0].document_id == record.document_id
    assert plan.new_documents == []


def test_hash_failure_does_not_mark_existing_document_deleted(
    tmp_path,
    monkeypatch,
):
    root = tmp_path / "pdfs"
    root.mkdir()

    pdf = root / "book.pdf"
    pdf.write_text("Document content")

    record = create_manifest_record(pdf, root)

    def mock_hash_failure(file_path):
        raise OSError("Simulated file read failure")

    monkeypatch.setattr(
        index_manager,
        "calculate_file_hash",
        mock_hash_failure,
    )

    plan = index_manager.plan_corpus_sync(
        root,
        manifest={record.document_id: record},
    )

    assert len(plan.failed_files) == 1
    assert plan.failed_files[0][0] == pdf
    assert plan.deleted_documents == []