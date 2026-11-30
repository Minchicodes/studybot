
import pymupdf
from pathlib import Path


def parse_pdf(file_path: str | Path) -> list[dict]:
    """
    Extract text from a PDF, preserving one record per page.

    Args:
        file_path: Path to the PDF file.

    Returns:
        A list of dictionaries containing page text and metadata.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError: If the file cannot be read as a PDF.
    """
    pdf_path = Path(file_path).expanduser()

    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    documents = []

    try:
        with pymupdf.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                content = page.get_text("text").strip()

                documents.append({
                    "document_name": pdf_path.name,
                    "document_type": "pdf",
                    "page_number": page_number,
                    "content": content,
                })

    except pymupdf.FileDataError as error:
        raise ValueError(
            f"Unable to read PDF: {pdf_path}"
        ) from error

    return documents
