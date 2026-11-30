
from pathlib import Path

from pydantic import ValidationError

from src.ingestion.schemas import ChunkRecord


def save_chunks(
    chunks: list[ChunkRecord],
    output_path: str | Path,
) -> None:
    """Save ChunkRecords to a JSONL file."""
    file_path = Path(output_path).expanduser()
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(chunk.model_dump_json() + "\n")


def load_chunks(input_path: str | Path) -> list[ChunkRecord]:
    """Load and validate ChunkRecords from a JSONL file."""
    file_path = Path(input_path).expanduser()

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Chunk file not found: {file_path}"
        )

    chunks = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunk = ChunkRecord.model_validate_json(line)
            except ValidationError as error:
                raise ValueError(
                    f"Invalid chunk record in {file_path}, "
                    f"line {line_number}"
                ) from error

            chunks.append(chunk)

    return chunks
