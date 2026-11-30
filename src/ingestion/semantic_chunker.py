import nltk
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
import numpy as np
from src.ingestion.schemas import ChunkRecord, PageRecord
from src.embeddings.model import get_embedding_model


def split_into_sentences(text: str) -> list[str]:
    """
    Split text into individual sentences.
    """
    if not text or not text.strip():
        return []

    return sent_tokenize(text)



EMBEDDING_DIMENSION = 384

# # Load the model only when embeddings are requested.
# _model = None


# def get_model() -> SentenceTransformer:
#     global _model

#     if _model is None:
#         _model = SentenceTransformer("all-MiniLM-L6-v2")

#     return _model




def generate_embeddings(sentences: list[str]) -> np.ndarray:
    """
    Generate normalized sentence embeddings.
    """
    if not sentences:
        return np.empty((0, EMBEDDING_DIMENSION))

    model = get_embedding_model()

    embeddings = model.encode(
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embeddings


def calculate_similarities(
    embeddings: np.ndarray,
) -> list[float]:
    """
    Calculate cosine similarity between adjacent sentence embeddings.
    """
    if len(embeddings) < 2:
        return []

    similarities = []

    for i in range(len(embeddings) - 1):
        similarity = np.dot(
            embeddings[i],
            embeddings[i + 1],
        )

        similarities.append(float(similarity))

    return similarities

def detect_breakpoints(
    similarities: list[float],
    breakpoint_percentile: float = 25,
) -> list[int]:
    """
    Identify semantic breakpoints using a percentile threshold.

    Returns the indices of similarities that fall below
    the calculated threshold.
    """
    if not 0 <= breakpoint_percentile <= 100:
        raise ValueError("breakpoint_percentile must be between 0 and 100.")

    if not similarities:
        return []

    threshold = np.percentile(
        similarities,
        breakpoint_percentile,
    )

    breakpoints = [
        index
        for index, similarity in enumerate(similarities)
        if similarity < threshold
    ]

    return breakpoints


def group_sentences(
    sentences: list[str],
    breakpoints: list[int],
    chunk_size: int = 500,
) -> list[list[str]]:
    """
    Group consecutive sentences using semantic breakpoints
    and a maximum chunk size.

    A breakpoint at index i means a new chunk starts
    after sentence i.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if not sentences:
        return []

    invalid_breakpoints = [
        index
        for index in breakpoints
        if index < 0 or index >= len(sentences) - 1
    ]

    if invalid_breakpoints:
        raise ValueError("Breakpoints must identify valid sentence boundaries.")

    breakpoint_set = set(breakpoints)

    groups = []
    current_group = []
    current_length = 0

    for index, sentence in enumerate(sentences):

        # Check whether a semantic boundary exists
        # between the previous sentence and this one.
        semantic_break = (
            current_group and index - 1 in breakpoint_set
        )

        if semantic_break:
            groups.append(current_group)
            current_group = []
            current_length = 0

        # Account for one space between sentences.
        additional_length = (
            len(sentence) if not current_group
            else len(sentence) + 1
        )

        # Enforce the maximum chunk size.
        if (
            current_group
            and current_length + additional_length > chunk_size
        ):
            groups.append(current_group)
            current_group = []
            current_length = 0
            additional_length = len(sentence)

        current_group.append(sentence)
        current_length += additional_length

    if current_group:
        groups.append(current_group)

    return groups

from nltk.tokenize import PunktTokenizer


def get_sentence_spans(text: str) -> list[tuple[int, int]]:
    """
    Return the start and end character positions of each sentence
    in the original text.

    End positions are exclusive.
    """
    if not text or not text.strip():
        return []

    tokenizer = PunktTokenizer("english")

    return list(tokenizer.span_tokenize(text))


def build_semantic_ranges(
    text: str,
    spans: list[tuple[int, int]],
    breakpoints: list[int],
    chunk_size: int,
) -> list[tuple[int, int]]:
    """
    Build contiguous source ranges using semantic boundaries
    and the maximum chunk size.

    A breakpoint at index i means split after sentence i.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if not spans:
        return []

    breakpoint_set = set(breakpoints)

    invalid_breakpoints = [
        index
        for index in breakpoint_set
        if index < 0 or index >= len(spans) - 1
    ]

    if invalid_breakpoints:
        raise ValueError("Invalid semantic breakpoint.")

    ranges = []

    chunk_start = 0
    current_sentence_end = spans[0][1]

    for index in range(1, len(spans)):
        next_sentence_end = spans[index][1]

        semantic_break = index - 1 in breakpoint_set

        candidate_length = next_sentence_end - chunk_start

        size_exceeded = candidate_length > chunk_size

        if semantic_break or size_exceeded:
            ranges.append(
                (chunk_start, current_sentence_end)
            )

            # Start the next chunk immediately after the
            # previous sentence, preserving whitespace.
            chunk_start = current_sentence_end

        current_sentence_end = next_sentence_end

    # Include the remaining original text, including trailing whitespace.
    ranges.append((chunk_start, len(text)))

    return ranges


def split_oversized_range(
    text: str,
    start_char: int,
    end_char: int,
    chunk_size: int,
) -> list[tuple[int, int]]:
    """
    Split an oversized source range at whitespace boundaries.

    If no whitespace boundary is available within the limit,
    fall back to a character boundary.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    ranges = []
    cursor = start_char

    while cursor < end_char:
        limit = min(cursor + chunk_size, end_char)

        if limit == end_char:
            ranges.append((cursor, limit))
            break

        # Find the last whitespace character before the limit.
        whitespace_positions = [
            index
            for index in range(cursor, limit)
            if text[index].isspace()
        ]

        if whitespace_positions:
            split_position = whitespace_positions[-1] + 1
        else:
            # An unbroken token is longer than the allowed size.
            # Character splitting is unavoidable in this case.
            split_position = limit

        ranges.append((cursor, split_position))
        cursor = split_position

    return ranges




def semantic_chunk_page(
    page: PageRecord,
    chunk_size: int = 500,
    breakpoint_percentile: float = 25,
) -> list[ChunkRecord]:
    """
    Semantically split a page into ChunkRecord objects.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if not 0 <= breakpoint_percentile <= 100:
        raise ValueError("breakpoint_percentile must be between 0 and 100.")

    text = page.cleaned_content

    if not text or not text.strip():
        return []

    # Step 1: Identify sentence positions in original text.
    spans = get_sentence_spans(text)

    if not spans:
        return []

    sentences = [
        text[start:end]
        for start, end in spans
    ]

    # Step 2: Generate sentence embeddings.
    embeddings = generate_embeddings(sentences)

    # Step 3: Calculate adjacent sentence similarities.
    similarities = calculate_similarities(embeddings)

    # Step 4: Detect semantic boundaries.
    breakpoints = detect_breakpoints(
        similarities,
        breakpoint_percentile=breakpoint_percentile,
    )

    # Step 5: Build ranges using exact source positions.
    semantic_ranges = build_semantic_ranges(
        text=text,
        spans=spans,
        breakpoints=breakpoints,
        chunk_size=chunk_size,
    )

    # Step 6: Split oversized ranges at word boundaries.
    final_ranges = []

    for start_char, end_char in semantic_ranges:
        final_ranges.extend(
            split_oversized_range(
                text=text,
                start_char=start_char,
                end_char=end_char,
                chunk_size=chunk_size,
            )
        )

    # Step 7: Create ChunkRecord objects.
    chunks = []

    for chunk_index, (start_char, end_char) in enumerate(final_ranges):

        content = text[start_char:end_char]

        if not content:
            continue

        chunk = ChunkRecord(
            chunk_id=(
                    f"{page.document_id}:"
                    f"page-{page.page_number}:"
                    f"semantic-chunk-{chunk_index}"
                ),
            document_name=page.document_name,
            document_id=page.document_id,
            document_type=page.document_type,
            page_number=page.page_number,
            chunk_index=chunk_index,
            content=content,
            start_char=start_char,
            end_char=end_char,
            metadata={
                "chunking_strategy": "semantic",
                "chunk_size": chunk_size,
                "breakpoint_percentile": breakpoint_percentile,
                "source_metadata": page.metadata,
            },
        )

        chunks.append(chunk)

    return chunks



#helper function to split a range of characters into smaller ranges based on chunk size
def split_source_range(
    start_char: int,
    end_char: int,
    chunk_size: int,
) -> list[tuple[int, int]]:
    """
    Split an original-text range into contiguous ranges
    that never exceed chunk_size characters.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    ranges = []

    for start in range(start_char, end_char, chunk_size):
        end = min(start + chunk_size, end_char)
        ranges.append((start, end))

    return ranges
