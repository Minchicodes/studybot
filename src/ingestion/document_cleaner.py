import re


def normalize_line_breaks(text: str) -> str:
    """
    Convert different line-ending formats to standard Unix line endings.
    """
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    return text


def normalize_whitespace(text: str) -> str:
    """
    Normalize unnecessary whitespace without flattening paragraphs.

    - Remove leading and trailing spaces from each line.
    - Replace repeated spaces/tabs within a line with one space.
    - Keep paragraph breaks.
    - Limit consecutive blank lines to a maximum of two.
    """
    normalized_lines = []

    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line)
        line = line.strip()
        normalized_lines.append(line)

    normalized_text = "\n".join(normalized_lines)

    # Replace 3 or more consecutive newlines with 2.
    normalized_text = re.sub(r"\n{3,}", "\n\n", normalized_text)

    return normalized_text.strip()


def clean_text(raw_content: str) -> str:
    """
    Apply the text-cleaning pipeline to extracted content.
    """
    if not isinstance(raw_content, str):
        raise TypeError("Content must be a string.")

    normalized_text = normalize_line_breaks(raw_content)
    cleaned_text = normalize_whitespace(normalized_text)

    return cleaned_text


def validate_page_content(content: str) -> None:
    """
    Validate the content type.

    Empty strings are allowed because a PDF page can legitimately
    contain no extractable text.
    """
    if not isinstance(content, str):
        raise TypeError("Page content must be a string.")