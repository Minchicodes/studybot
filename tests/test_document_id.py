import pytest

from src.ingestion.document_identity import (
    calculate_file_hash,
    generate_document_id,
)


def test_document_id_is_deterministic(tmp_path):
    root = tmp_path / "pdfs"
    root.mkdir()

    file_path = root / "book.pdf"
    file_path.write_text("sample content")

    id_1 = generate_document_id(file_path, root)
    id_2 = generate_document_id(file_path, root)

    assert id_1 == id_2


def test_different_paths_generate_different_ids(tmp_path):
    root = tmp_path / "pdfs"
    root.mkdir()

    file_1 = root / "book1.pdf"
    file_2 = root / "book2.pdf"

    file_1.write_text("same content")
    file_2.write_text("same content")

    id_1 = generate_document_id(file_1, root)
    id_2 = generate_document_id(file_2, root)

    assert id_1 != id_2


def test_document_id_does_not_change_when_content_changes(tmp_path):
    root = tmp_path / "pdfs"
    root.mkdir()

    file_path = root / "book.pdf"
    file_path.write_text("original content")

    original_id = generate_document_id(file_path, root)

    file_path.write_text("updated content")

    updated_id = generate_document_id(file_path, root)

    assert original_id == updated_id


def test_document_outside_root_raises_error(tmp_path):
    root = tmp_path / "pdfs"
    root.mkdir()

    outside_file = tmp_path / "outside.pdf"
    outside_file.write_text("content")

    with pytest.raises(ValueError, match="outside corpus directory"):
        generate_document_id(outside_file, root)


def test_file_hash_is_deterministic(tmp_path):
    file_path = tmp_path / "book.pdf"
    file_path.write_text("sample content")

    hash_1 = calculate_file_hash(file_path)
    hash_2 = calculate_file_hash(file_path)

    assert hash_1 == hash_2


def test_file_hash_changes_when_content_changes(tmp_path):
    file_path = tmp_path / "book.pdf"
    file_path.write_text("original content")

    original_hash = calculate_file_hash(file_path)

    file_path.write_text("updated content")

    updated_hash = calculate_file_hash(file_path)

    assert original_hash != updated_hash