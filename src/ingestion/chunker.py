
from src.ingestion.schemas import ChunkRecord, PageRecord


def chunk_page(
    page: PageRecord,
    chunk_size: int = 500,
    chunk_overlap: int = 0,
) -> list[ChunkRecord]:
    """
    Split one page into fixed-size character chunks.

    Chunk offsets refer to the page's cleaned_content.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    text = page.cleaned_content
    chunks = []

    start = 0
    chunk_index = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        content = text[start:end]

        chunk = ChunkRecord(
            chunk_id=(
    f"{page.document_name}:"
    f"page-{page.page_number}:"
    f"chunk-{chunk_index}"
),
            document_name=page.document_name,
            document_id=page.document_id,
            document_type=page.document_type,
            page_number=page.page_number,
            chunk_index=chunk_index,
            content=content,
            start_char=start,
            end_char=end,
            metadata={
                "chunking_strategy": "fixed_size",
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "source_metadata": page.metadata,
            },
        )

        chunks.append(chunk)

        # Stop once the end of the page has been reached
        if end == len(text):
            break

        start = end - chunk_overlap
        chunk_index += 1

    return chunks
