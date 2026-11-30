import pytest

from src.ingestion.document_cleaner import (
    clean_text,
    normalize_line_breaks,
    normalize_whitespace,
    validate_page_content,
)


def test_normalize_windows_line_breaks():
    text = "First line\r\nSecond line\r\nThird line"

    result = normalize_line_breaks(text)

    assert result == "First line\nSecond line\nThird line"


def test_normalize_old_mac_line_breaks():
    text = "First line\rSecond line"

    result = normalize_line_breaks(text)

    assert result == "First line\nSecond line"


def test_normalize_repeated_spaces():
    text = "Machine    Learning     is   interesting."

    result = normalize_whitespace(text)

    assert result == "Machine Learning is interesting."


def test_preserve_paragraph_breaks():
    text = "First paragraph.\n\nSecond paragraph."

    result = normalize_whitespace(text)

    assert result == "First paragraph.\n\nSecond paragraph."


def test_reduce_excessive_blank_lines():
    text = "First paragraph.\n\n\n\nSecond paragraph."

    result = normalize_whitespace(text)

    assert result == "First paragraph.\n\nSecond paragraph."


def test_preserve_bullet_structure():
    text = "•  First point\n•  Second point"

    result = normalize_whitespace(text)

    assert result == "• First point\n• Second point"


def test_clean_text_combines_normalization_steps():
    text = "First   line\r\n\r\nSecond    line"

    result = clean_text(text)

    assert result == "First line\n\nSecond line"


def test_clean_text_rejects_non_string_input():
    with pytest.raises(TypeError):
        clean_text(None)


def test_validate_page_content_allows_empty_string():
    validate_page_content("")


def test_validate_page_content_rejects_non_string():
    with pytest.raises(TypeError):
        validate_page_content(None)