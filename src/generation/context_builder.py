

def build_context(
    retrieved_chunks: list[dict],
    max_context_chars: int = 12000,
) -> str:
    """
    Format retrieved chunks into a context string for the LLM.
    """
    if max_context_chars <= 0:
        raise ValueError("max_context_chars must be greater than zero.")

    if not retrieved_chunks:
        return ""

    context_parts = []
    current_length = 0

    for chunk in retrieved_chunks:
        metadata = chunk["metadata"]

        chunk_text = (
            f"Source: {metadata['document_name']}\n"
            f"Page: {metadata['page_number']}\n"
            f"Content:\n{chunk['content']}"
        )

        separator = "\n\n---\n\n" if context_parts else ""
        addition = separator + chunk_text

        remaining = max_context_chars - current_length

        if len(addition) > remaining:
            if not context_parts:
                context_parts.append(chunk_text[:max_context_chars])
            break

        context_parts.append(addition)
        current_length += len(addition)

    return "".join(context_parts)
