from dataclasses import dataclass
from pathlib import Path


@dataclass
class DocumentCandidate:
    """A discovered document and its current identity information."""

    file_path: Path
    document_id: str
    file_hash: str