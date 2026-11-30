
import pymupdf
import pytest

from src.ingestion.pdf_parser import parse_pdf


def create_test_pdf(file_path):
    """Create a small two-page PDF for testing."""
    with pymupdf.open() as pdf:
        page1 = pdf.new_page()
        page1.insert_text((72, 72), "Introduction to Machine Learning")

        pdf.new_page()  # Intentionally leave page 2 blank

        pdf.save(file_path)


def test_pdf_parser_returns_all_pages(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path)

    documents = parse_pdf(pdf_path)

    assert len(documents) == 2


def test_pdf_parser_preserves_page_numbers(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path)

    documents = parse_pdf(pdf_path)

    assert documents[0]["page_number"] == 1
    assert documents[1]["page_number"] == 2


def test_pdf_parser_extracts_text(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path)

    documents = parse_pdf(pdf_path)

    assert "Introduction to Machine Learning" in documents[0]["content"]


def test_pdf_parser_preserves_empty_pages(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path)

    documents = parse_pdf(pdf_path)

    assert documents[1]["content"] == ""


def test_pdf_parser_preserves_metadata(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_test_pdf(pdf_path)

    documents = parse_pdf(pdf_path)

    first_page = documents[0]

    assert first_page["document_name"] == "sample.pdf"
    assert first_page["document_type"] == "pdf"


def test_pdf_parser_raises_error_for_missing_file(tmp_path):
    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        parse_pdf(pdf_path)


def test_pdf_parser_rejects_invalid_pdf(tmp_path):
    pdf_path = tmp_path / "invalid.pdf"
    pdf_path.write_text("This is not a valid PDF")

    with pytest.raises(ValueError):
        parse_pdf(pdf_path)
