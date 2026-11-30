from collections import defaultdict
import random
import numpy as np

from src.embeddings.embedding_generator import generate_embeddings

from src.ingestion.schemas import ChunkRecord


def group_chunks_by_page(
    chunks: list[ChunkRecord],
) -> dict[tuple[str, int], list[ChunkRecord]]:

    grouped = defaultdict(list)

    for chunk in chunks:
        key = (
            chunk.document_id,
            chunk.page_number,
        )

        grouped[key].append(chunk)

    return dict(grouped)


def sample_pages(
    chunks: list[ChunkRecord],
    samples_per_document: int = 12,
    seed: int = 42,
) -> dict[str, list[ChunkRecord]]:
    """
    Select representative pages from each document.

    Returns a mapping of document_id to sampled chunks.
    """

    grouped = group_chunks_by_page(chunks)

    pages_by_document = defaultdict(list)

    for (document_id, page_number), page_chunks in grouped.items():
        pages_by_document[document_id].append(page_chunks)

    rng = random.Random(seed)

    sampled = {}

    for document_id, pages in pages_by_document.items():

        count = min(samples_per_document, len(pages))

        selected_pages = rng.sample(pages, count)

        sampled[document_id] = [
            chunk
            for page in selected_pages
            for chunk in page
        ]

    return sampled


def sample_related_page_pairs(
    chunks: list[ChunkRecord],
    pairs_per_document: int = 3,
    candidate_pool_size: int = 30,
    seed: int = 42,
) -> dict[str, list[list[ChunkRecord]]]:
    """
    Identify semantically related page pairs within each document.

    Returns:
        {
            document_id: [
                [chunks_from_page_1, chunks_from_page_2],
                ...
            ]
        }
    """

    if pairs_per_document <= 0:
        raise ValueError("pairs_per_document must be positive.")

    if candidate_pool_size <= 0:
        raise ValueError("candidate_pool_size must be positive.")

    grouped = group_chunks_by_page(chunks)

    pages_by_document = defaultdict(list)

    for (document_id, page_number), page_chunks in grouped.items():
        ordered_chunks = sorted(
            page_chunks,
            key=lambda chunk: chunk.chunk_index,
        )

        page_text = "\n".join(
            chunk.content for chunk in ordered_chunks
        )

        if page_text.strip():
            pages_by_document[document_id].append(
                (page_number, ordered_chunks, page_text)
            )

    rng = random.Random(seed)
    related_pairs = {}

    for document_id, pages in pages_by_document.items():

        if len(pages) < 2:
            related_pairs[document_id] = []
            continue

        page_texts = [
            page[2][:6000]
            for page in pages
        ]

        embeddings = generate_embeddings(page_texts)

        # Normalized embeddings make dot product equivalent
        # to cosine similarity.
        similarity_matrix = embeddings @ embeddings.T

        # Get each unique page pair only once.
        row_indices, col_indices = np.triu_indices(
            len(pages),
            k=1,
        )

        similarities = similarity_matrix[
            row_indices,
            col_indices,
        ]

        ranked_indices = np.argsort(similarities)[::-1]

        candidate_pairs = [
            (
                int(row_indices[index]),
                int(col_indices[index]),
            )
            for index in ranked_indices[
                :candidate_pool_size
            ]
        ]

        # Randomize within the high-similarity candidate pool
        # to introduce some diversity.
        rng.shuffle(candidate_pairs)

        selected_pairs = []
        used_pages = set()

        for first_index, second_index in candidate_pairs:

            if (
                first_index in used_pages
                or second_index in used_pages
            ):
                continue

            first_page = pages[first_index][1]
            second_page = pages[second_index][1]

            selected_pairs.append(
                first_page + second_page
            )

            used_pages.add(first_index)
            used_pages.add(second_index)

            if len(selected_pairs) >= pairs_per_document:
                break

        related_pairs[document_id] = selected_pairs

    return related_pairs
