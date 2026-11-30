
from src.ingestion.schemas import ChunkRecord, PageRecord


SEPARATORS = ["\n\n", "\n", ". ", " ", ""]



def split_text_recursive(
    text: str,
    chunk_size: int,
    separators: list[str] | None = None,
) -> list[str]:
    """
    Recursively split text while preserving all original characters.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    if separators is None:
        separators = SEPARATORS

    if not separators:
        return [
            text[i:i + chunk_size]
            for i in range(0, len(text), chunk_size)
        ]

    separator = separators[0]

    if separator == "":
        pieces = list(text)
    else:
        raw_parts = text.split(separator)

        # Attach each separator to the preceding piece.
        pieces = [
            part + separator
            for part in raw_parts[:-1]
        ]
        pieces.append(raw_parts[-1])

    chunks = []
    current = ""

    for piece in pieces:
        if len(piece) > chunk_size:
            if current:
                chunks.append(current)
                current = ""

            chunks.extend(
                split_text_recursive(
                    piece,
                    chunk_size,
                    separators[1:],
                )
            )

        elif len(current) + len(piece) <= chunk_size:
            current += piece

        else:
            if current:
                chunks.append(current)

            current = piece

    if current:
        chunks.append(current)

    return chunks



def recursive_chunk_page(
    page: PageRecord,
    chunk_size: int = 500,
) -> list[ChunkRecord]:
    """
    Create recursive chunks for one source page.
    Character offsets refer to cleaned_content.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    text = page.cleaned_content
    text_chunks = split_text_recursive(text, chunk_size)

    chunks = []
    search_position = 0

    for index, content in enumerate(text_chunks):
        start = text.find(content, search_position)

        if start == -1:
            raise ValueError(
                "Unable to locate chunk in original page content."
            )

        end = start + len(content)
        search_position = end

        chunks.append(
            ChunkRecord(
                chunk_id=(
                    f"{page.document_id}:"
                    f"page-{page.page_number}:"
                    f"recursive-chunk-{index}"
                ),
                document_name=page.document_name,
                document_id=page.document_id,
                document_type=page.document_type,
                page_number=page.page_number,
                chunk_index=index,
                content=content,
                start_char=start,
                end_char=end,
                metadata={
                    "chunking_strategy": "recursive",
                    "chunk_size": chunk_size,
                    "chunk_overlap": 0,
                    "source_metadata": page.metadata,
                },
            )
        )

    return chunks
