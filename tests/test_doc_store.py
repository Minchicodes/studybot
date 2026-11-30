
import pytest

from src.ingestion.document_store import save_records, load_records
from src.ingestion.schemas import PageRecord


@pytest.fixture
def sample_records():
    return [
        PageRecord(
            document_name="sample.pdf",
            document_type="pdf",
            page_number=1,
            raw_content="Raw page one.",
            cleaned_content="Raw page one.",
            metadata={"extraction_method": "pymupdf"},
        ),
        PageRecord(
            document_name="sample.pdf",
            document_type="pdf",
            page_number=2,
            raw_content="Raw page two.",
            cleaned_content="Raw page two.",
            metadata={"extraction_method": "pymupdf"},
        ),
    ]


def test_save_and_load_records(tmp_path, sample_records):
    output_path = tmp_path / "processed" / "sample.jsonl"

    save_records(sample_records, output_path)
    loaded_records = load_records(output_path)

    assert len(loaded_records) == 2
    assert loaded_records == sample_records


def test_save_creates_parent_directory(tmp_path, sample_records):
    output_path = tmp_path / "new_folder" / "sample.jsonl"

    save_records(sample_records, output_path)

    assert output_path.is_file()


def test_save_empty_records(tmp_path):
    output_path = tmp_path / "empty.jsonl"

    save_records([], output_path)

    assert output_path.is_file()
    assert output_path.read_text(encoding="utf-8") == ""


def test_load_empty_file(tmp_path):
    input_path = tmp_path / "empty.jsonl"
    input_path.write_text("", encoding="utf-8")

    assert load_records(input_path) == []


def test_load_missing_file_raises_error(tmp_path):
    input_path = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError):
        load_records(input_path)


def test_load_invalid_jsonl_reports_line_number(tmp_path):
    input_path = tmp_path / "invalid.jsonl"
    input_path.write_text(
        '{"document_name":"sample.pdf"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 1"):
        load_records(input_path)
