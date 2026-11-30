from pathlib import Path

from src.ingestion.chunk_store import save_chunks, load_chunks
from src.ingestion.schemas import ChunkRecord


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CHUNKS_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chunks"
)


def get_chunk_file_path(
    document_id: str,
    chunks_directory: str | Path = DEFAULT_CHUNKS_DIRECTORY,
) -> Path:
    """Return the JSONL storage path for a document's chunks."""

    if not document_id or not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    # Prevent path traversal or accidental nested filenames.
    if Path(document_id).name != document_id:
        raise ValueError("Document ID must be a filename-safe identifier.")

    return Path(chunks_directory).expanduser() / f"{document_id}.jsonl"


def save_document_chunks(
    document_id: str,
    chunks: list[ChunkRecord],
    chunks_directory: str | Path = DEFAULT_CHUNKS_DIRECTORY,
) -> Path:
    """Persist chunks belonging to one document."""

    for chunk in chunks:
        if chunk.document_id != document_id:
            raise ValueError(
                f"Chunk document ID mismatch: expected {document_id}, "
                f"received {chunk.document_id}."
            )

    output_path = get_chunk_file_path(
        document_id,
        chunks_directory,
    )

    save_chunks(chunks, output_path)

    return output_path


def load_document_chunks(
    document_id: str,
    chunks_directory: str | Path = DEFAULT_CHUNKS_DIRECTORY,
) -> list[ChunkRecord]:
    """Load chunks belonging to one document."""

    input_path = get_chunk_file_path(
        document_id,
        chunks_directory,
    )

    return load_chunks(input_path)