from pathlib import Path
from typing import Callable

from src.ingestion.document_identity import generate_document_id
from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.ppt_parser import parse_ppt
from src.ingestion.document_cleaner import clean_text
from src.ingestion.schemas import PageRecord


PARSER_REGISTRY: dict[str, Callable] = {
    ".pdf": parse_pdf,
    ".pptx": parse_ppt,
}


def load_document(
    file_path: str | Path,
    root_directory: str | Path | None = None,
) -> list[PageRecord]:
    document_path = Path(file_path).expanduser().resolve()

    if not document_path.is_file():
        raise FileNotFoundError(f"Document not found: {document_path}")

    file_extension = document_path.suffix.lower()
    parser = PARSER_REGISTRY.get(file_extension)

    if parser is None:
        raise ValueError(
            f"Unsupported document type: {file_extension}"
        )

    # If no corpus root is supplied, use the document's parent folder.
    corpus_root = (
        Path(root_directory).expanduser().resolve()
        if root_directory is not None
        else document_path.parent
    )

    document_id = generate_document_id(
        file_path=document_path,
        root_directory=corpus_root,
    )

    parsed_pages = parser(document_path)
    page_records = []

    for page in parsed_pages:
        raw_content = page["content"]

        record = PageRecord(
            document_id=document_id,
            document_name=page["document_name"],
            document_type=page["document_type"],
            page_number=page["page_number"],
            raw_content=raw_content,
            cleaned_content=clean_text(raw_content),
            metadata={
                "source_path": str(document_path),
                "extraction_method": (
                    "pymupdf"
                    if file_extension == ".pdf"
                    else "python-pptx"
                ),
                "content_length": len(raw_content),
            },
        )

        page_records.append(record)

    return page_records