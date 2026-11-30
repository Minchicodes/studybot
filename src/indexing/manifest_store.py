import json
from pathlib import Path

from pydantic import ValidationError

from src.ingestion.schemas import ManifestRecord


def save_manifest(
    records: dict[str, ManifestRecord],
    output_path: str | Path,
) -> None:
    """
    Save document manifest records as a JSON file.

    Dictionary keys must match their records' document IDs.
    """
    file_path = Path(output_path).expanduser()
    file_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_data = {}

    for document_id, record in records.items():
        if document_id != record.document_id:
            raise ValueError(
                f"Manifest key {document_id} does not match "
                f"record document_id {record.document_id}"
            )

        manifest_data[document_id] = record.model_dump(mode="json")

    # Write to a temporary file first to avoid leaving
    # a partially written manifest if the process is interrupted.
    temporary_path = file_path.with_suffix(file_path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(manifest_data, file, indent=4)

    temporary_path.replace(file_path)


def load_manifest(
    input_path: str | Path,
) -> dict[str, ManifestRecord]:
    """
    Load and validate manifest records from a JSON file.

    Returns an empty dictionary if the manifest does not exist.
    """
    file_path = Path(input_path).expanduser()

    if not file_path.exists():
        return {}

    if not file_path.is_file():
        raise ValueError(f"Manifest path is not a file: {file_path}")

    try:
        with file_path.open("r", encoding="utf-8") as file:
            manifest_data = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in manifest: {file_path}"
        ) from error

    if not isinstance(manifest_data, dict):
        raise ValueError("Manifest must contain a JSON object.")

    records = {}

    for document_id, record_data in manifest_data.items():
        try:
            record = ManifestRecord.model_validate(record_data)
        except ValidationError as error:
            raise ValueError(
                f"Invalid manifest record for document: {document_id}"
            ) from error

        if document_id != record.document_id:
            raise ValueError(
                f"Manifest key {document_id} does not match "
                f"record document_id {record.document_id}"
            )

        records[document_id] = record

    return records