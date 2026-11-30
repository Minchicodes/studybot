from dataclasses import dataclass
from pathlib import Path

from src.ingestion.document_loader import load_document
from src.ingestion.schemas import ChunkRecord
from src.ingestion.semantic_chunker import semantic_chunk_page
from src.indexing.models import DocumentCandidate


@dataclass
class ProcessedDocument:
    """A successfully loaded and chunked document."""

    candidate: DocumentCandidate
    chunks: list[ChunkRecord]
    page_count: int


def process_document(
    candidate: DocumentCandidate,
    corpus_directory: str | Path,
    chunk_size: int = 500,
    breakpoint_percentile: int = 25,
) -> ProcessedDocument:
    """
    Load a document and generate semantic chunks.

    Does not persist chunks or modify any indexes.
    """
    pages = load_document(
        candidate.file_path,
        root_directory=corpus_directory,
    )

    chunks = []

    for page in pages:
        page_chunks = semantic_chunk_page(
            page,
            chunk_size=chunk_size,
            breakpoint_percentile=breakpoint_percentile,
        )

        chunks.extend(page_chunks)

    return ProcessedDocument(
        candidate=candidate,
        chunks=chunks,
        page_count=len(pages),
    )