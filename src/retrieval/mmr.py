import numpy as np
from src.embeddings.embedding_generator import generate_embeddings
from src.vector_store.chroma_store import search_chunks


def select_mmr(
    query_embedding: np.ndarray,
    candidate_embeddings: np.ndarray,
    n_results: int = 5,
    lambda_mult: float = 0.5,
) -> list[int]:
    """
    Select diverse, relevant candidates using Maximal Marginal Relevance.

    Returns the indices of selected candidates in selection order.
    """

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    if not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult must be between 0 and 1.")

    if candidate_embeddings.ndim != 2:
        raise ValueError("Candidate embeddings must be a 2D array.")

    if query_embedding.ndim != 1:
        raise ValueError("Query embedding must be a 1D array.")

    if candidate_embeddings.shape[1] != query_embedding.shape[0]:
        raise ValueError("Embedding dimensions must match.")

    if len(candidate_embeddings) == 0:
        return []

    # Similarity of every candidate to the query
    relevance_scores = candidate_embeddings @ query_embedding

    # Similarity between every pair of candidates
    similarity_matrix = candidate_embeddings @ candidate_embeddings.T

    selected = []
    remaining = list(range(len(candidate_embeddings)))

    while remaining and len(selected) < n_results:

        mmr_scores = []

        for candidate_index in remaining:

            if not selected:
                redundancy = 0.0
            else:
                redundancy = max(
                    similarity_matrix[candidate_index, selected]
                )

            mmr_score = (
                lambda_mult * relevance_scores[candidate_index]
                - (1 - lambda_mult) * redundancy
            )

            mmr_scores.append(mmr_score)

        best_position = int(np.argmax(mmr_scores))
        best_candidate = remaining.pop(best_position)

        selected.append(best_candidate)

    return selected

def search_mmr(
    query: str,
    n_results: int = 5,
    candidate_count: int = 20,
    lambda_mult: float = 0.5,
    min_similarity: float | None = None,
    where: dict | None = None,
) -> list[dict]:
    """
    Retrieve relevant candidates from ChromaDB and select
    diverse results using MMR.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    if candidate_count <= 0:
        raise ValueError("candidate_count must be greater than zero.")

    # Step 1: Retrieve candidate chunks from ChromaDB
    candidates = search_chunks(
        query=query,
        n_results=candidate_count,
        min_similarity=min_similarity,
        where=where,
    )

    if not candidates:
        return []

    # Step 2: Generate embeddings for query and candidates
    query_embedding = generate_embeddings([query])[0]

    candidate_texts = [
        candidate["content"] for candidate in candidates
    ]

    candidate_embeddings = generate_embeddings(candidate_texts)

    # Step 3: Select diverse candidates using MMR
    selected_indices = select_mmr(
        query_embedding=query_embedding,
        candidate_embeddings=candidate_embeddings,
        n_results=n_results,
        lambda_mult=lambda_mult,
    )

    # Step 4: Return selected chunks in MMR ranking order
    results = []

    for rank, index in enumerate(selected_indices, start=1):
        result = candidates[index].copy()
        result["mmr_rank"] = rank
        results.append(result)

    return results
