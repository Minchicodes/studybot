import json

import pytest

from src.ingestion.schemas import ManifestRecord
from src.indexing.manifest_store import (
    load_manifest,
    save_manifest,
)


@pytest.fixture
def sample_record():
    return ManifestRecord(
        document_id="doc_001",
        document_name="MachineLearning.pdf",
        relative_path="MachineLearning.pdf",
        file_hash="abc123",
        document_type="pdf",
        chunk_count=25,
    )


def test_save_and_load_manifest(tmp_path, sample_record):
    manifest_path = tmp_path / "manifest.json"

    records = {
        sample_record.document_id: sample_record
    }

    save_manifest(records, manifest_path)

    loaded_records = load_manifest(manifest_path)

    assert len(loaded_records) == 1
    assert loaded_records["doc_001"].document_name == "MachineLearning.pdf"
    assert loaded_records["doc_001"].chunk_count == 25


def test_load_missing_manifest_returns_empty_dict(tmp_path):
    manifest_path = tmp_path / "manifest.json"

    records = load_manifest(manifest_path)

    assert records == {}


def test_save_manifest_creates_parent_directory(
    tmp_path,
    sample_record,
):
    manifest_path = tmp_path / "nested" / "manifest.json"

    save_manifest(
        {"doc_001": sample_record},
        manifest_path,
    )

    assert manifest_path.is_file()


def test_load_manifest_rejects_invalid_record(tmp_path):
    manifest_path = tmp_path / "manifest.json"

    manifest_path.write_text(
        json.dumps({
            "doc_001": {
                "document_id": "doc_001",
                "document_name": "MachineLearning.pdf",
            }
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid manifest record"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_mismatched_document_id(tmp_path):
    manifest_path = tmp_path / "manifest.json"

    manifest_path.write_text(
        json.dumps({
            "doc_001": {
                "document_id": "doc_002",
                "document_name": "MachineLearning.pdf",
                "relative_path": "MachineLearning.pdf",
                "file_hash": "abc123",
                "document_type": "pdf",
                "chunk_count": 25,
                "indexed_at": "2026-11-26T12:00:00Z",
            }
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_invalid_json(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_manifest(manifest_path)


def test_save_manifest_rejects_mismatched_key(sample_record, tmp_path):
    manifest_path = tmp_path / "manifest.json"

    with pytest.raises(ValueError, match="does not match"):
        save_manifest(
            {"wrong_id": sample_record},
            manifest_path,
        )