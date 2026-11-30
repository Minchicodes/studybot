import pytest

from pydantic import ValidationError

from src.ingestion.schemas import PageRecord

"""
Tests for the PageRecord Pydantic schema.

Verifies required fields, validation constraints, metadata defaults,
extra-field handling, and model serialization.
"""


def test_create_valid_page_record():
    page = PageRecord(
        document_name="machine_learning.pdf",
        document_type="pdf",
        page_number=1,
        raw_content="Raw extracted text",
        cleaned_content="Cleaned extracted text",
    )

    assert page.document_name == "machine_learning.pdf"
    assert page.document_type == "pdf"
    assert page.page_number == 1


def test_metadata_defaults_to_empty_dictionary():
    page = PageRecord(
        document_name="machine_learning.pdf",
        document_type="pdf",
        page_number=1,
        raw_content="Raw text",
        cleaned_content="Cleaned text",
    )

    assert page.metadata == {}


def test_reject_invalid_document_type():
    with pytest.raises(ValidationError):
        PageRecord(
            document_name="machine_learning.pdf",
            document_type="doc",
            page_number=1,
            raw_content="Raw text",
            cleaned_content="Cleaned text",
        )


def test_reject_invalid_page_number():
    with pytest.raises(ValidationError):
        PageRecord(
            document_name="machine_learning.pdf",
            document_type="pdf",
            page_number=0,
            raw_content="Raw text",
            cleaned_content="Cleaned text",
        )


def test_reject_missing_document_name():
    with pytest.raises(ValidationError):
        PageRecord(
            document_name="",
            document_type="pdf",
            page_number=1,
            raw_content="Raw text",
            cleaned_content="Cleaned text",
        )


def test_reject_unexpected_fields():
    with pytest.raises(ValidationError):
        PageRecord(
            document_name="machine_learning.pdf",
            document_type="pdf",
            page_number=1,
            raw_content="Raw text",
            cleaned_content="Cleaned text",
            unexpected_field="some value",
        )


def test_page_record_serialization():
    page = PageRecord(
        document_name="machine_learning.pdf",
        document_type="pdf",
        page_number=1,
        raw_content="Raw text",
        cleaned_content="Cleaned text",
        metadata={"source": "lecture slides"},
    )

    result = page.model_dump()

    assert isinstance(result, dict)
    assert result["metadata"]["source"] == "lecture slides"