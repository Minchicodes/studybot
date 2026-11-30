import hashlib
from pathlib import Path


def generate_document_id(
    file_path: str | Path,
    root_directory: str | Path,
) -> str:
    """
    Generate a stable document ID from the file's relative path.

    The ID remains the same when file contents change,
    as long as the file stays at the same relative path.
    """
    path = Path(file_path).expanduser().resolve()
    root = Path(root_directory).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    try:
        relative_path = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Document {path} is outside corpus directory {root}"
        ) from exc

    normalized_path = relative_path.as_posix().casefold()

    digest = hashlib.sha256(
        normalized_path.encode("utf-8")
    ).hexdigest()

    return f"doc_{digest}"


def calculate_file_hash(file_path: str | Path) -> str:
    """
    Calculate SHA-256 hash of a file's contents.

    Reads the file in blocks to avoid loading large files into memory.
    """
    path = Path(file_path).expanduser()

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    hasher = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(block)

    return hasher.hexdigest()