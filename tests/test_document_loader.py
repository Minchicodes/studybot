import pytest
import pymupdf

from pptx import Presentation

from src.ingestion.document_loader import load_document


def create_sample_pdf(file_path):
    """Create a small PDF for testing."""

    pdf = pymupdf.open()

    page1 = pdf.new_page()
    page1.insert_text((50, 50), "First PDF page")

    page2 = pdf.new_page()
    page2.insert_text((50, 50), "Second PDF page")

    pdf.save(file_path)
    pdf.close()


def create_sample_pptx(file_path):
    """Create a small PowerPoint for testing."""

    presentation = Presentation()

    slide1 = presentation.slides.add_slide(
        presentation.slide_layouts[6]
    )
    textbox1 = slide1.shapes.add_textbox(
        100000, 100000, 5000000, 1000000
    )
    textbox1.text = "First PowerPoint slide"

    slide2 = presentation.slides.add_slide(
        presentation.slide_layouts[6]
    )
    textbox2 = slide2.shapes.add_textbox(
        100000, 100000, 5000000, 1000000
    )
    textbox2.text = "Second PowerPoint slide"

    presentation.save(file_path)


def test_load_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    create_sample_pdf(pdf_path)

    records = load_document(pdf_path)

    assert len(records) == 2
    assert records[0].document_type == "pdf"
    assert records[0].page_number == 1
    assert "First PDF page" in records[0].raw_content
    assert records[0].cleaned_content == "First PDF page"


def test_load_pptx(tmp_path):
    ppt_path = tmp_path / "sample.pptx"
    create_sample_pptx(ppt_path)

    records = load_document(ppt_path)

    assert len(records) == 2
    assert records[0].document_type == "pptx"
    assert records[0].page_number == 1
    assert "First PowerPoint slide" in records[0].raw_content
    assert records[0].cleaned_content == "First PowerPoint slide"


def test_loader_preserves_empty_pages(tmp_path):
    pdf_path = tmp_path / "empty_page.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(pdf_path)
    pdf.close()

    records = load_document(pdf_path)

    assert len(records) == 1
    assert records[0].raw_content == ""
    assert records[0].cleaned_content == ""


def test_loader_raises_error_for_missing_file(tmp_path):
    missing_file = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        load_document(missing_file)


def test_loader_rejects_unsupported_format(tmp_path):
    txt_path = tmp_path / "sample.docx"
    txt_path.write_text("Sample content")

    with pytest.raises(ValueError, match="Unsupported document type"):
        load_document(txt_path)