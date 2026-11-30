
from typing import Any, Literal
from datetime import datetime, timezone

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class PageRecord(BaseModel):
    """
    Standardized representation of one extracted document page.
    """

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    document_name: str = Field(min_length=1)
    document_type: Literal["pdf", "pptx", "txt"]
    page_number: int = Field(ge=1)

    raw_content: str
    cleaned_content: str

    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkRecord(BaseModel):
    """
    Standardized representation of a chunk extracted from a page.
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_name: str = Field(min_length=1)
    document_type: Literal["pdf", "pptx", "txt"]
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=1)

    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("content")
    @classmethod
    def content_must_not_be_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Chunk content cannot be empty or whitespace.")
        return value

class ManifestRecord(BaseModel):
    """
    Tracks the indexing state of one source document.
    """

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1)
    document_name: str = Field(min_length=1)
    relative_path: str = Field(min_length=1)
    file_hash: str = Field(min_length=1)
    document_type: Literal["pdf", "pptx", "txt"]
    chunk_count: int = Field(ge=0)
    indexed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )