
from dataclasses import dataclass, field
from pathlib import Path

from src.ingestion.document_loader import (
    PARSER_REGISTRY,
    load_document,
)
from src.ingestion.schemas import PageRecord


@dataclass
class BatchLoadResult:
    """Results from loading a directory of documents."""

    pages: list[PageRecord] = field(default_factory=list)
    successful_files: list[Path] = field(default_factory=list)
    failed_files: list[tuple[Path, str]] = field(default_factory=list)


def discover_documents(directory: str | Path) -> list[Path]:
    """
    Recursively discover supported documents in a directory.

    Returns files in deterministic, case-insensitive alphabetical order.
    """
    directory_path = Path(directory).expanduser()

    if not directory_path.exists():
        raise FileNotFoundError(
            f"Directory not found: {directory_path}"
        )

    if not directory_path.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, got: {directory_path}"
        )

    supported_extensions = set(PARSER_REGISTRY)

    documents = [
        path
        for path in directory_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in supported_extensions
    ]

    return sorted(
        documents,
        key=lambda path: str(path).lower(),
    )


def load_documents_from_directory(
    directory: str | Path,
) -> BatchLoadResult:
    """
    Load all supported documents in a directory.

    Each document is processed using the existing load_document()
    function. A failure in one document does not stop the batch.
    """
    documents = discover_documents(directory)
    result = BatchLoadResult()

    for document_path in documents:
        try:
            page_records = load_document(document_path, root_directory=directory)

            result.pages.extend(page_records)
            result.successful_files.append(document_path)

        except Exception as exc:
            result.failed_files.append(
                (document_path, str(exc))
            )

    return result
