
from pathlib import Path

from pydantic import ValidationError

from src.ingestion.schemas import PageRecord

"""
Utilities for persisting PageRecord objects in JSON Lines format.

Records are written one per line and are validated against the PageRecord
schema when loaded.
"""


def save_records(
    records: list[PageRecord],
    output_path: str | Path,
) -> None:
    """
    Save PageRecord objects to a JSONL file.
    Each record is written as one JSON object per line.
    """
    file_path = Path(output_path).expanduser()
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(record.model_dump_json() + "\n")


def load_records(input_path: str | Path) -> list[PageRecord]:
    """
    Load PageRecord objects from a JSONL file.
    Each non-empty line is validated against the PageRecord schema.
    """
    file_path = Path(input_path).expanduser()

    if not file_path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")

    records = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = PageRecord.model_validate_json(line)
            except ValidationError as error:
                raise ValueError(
                    f"Invalid record in {file_path}, line {line_number}"
                ) from error

            records.append(record)

    return records
