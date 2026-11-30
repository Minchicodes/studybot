
from collections import defaultdict

from rank_bm25 import BM25Okapi

from src.ingestion.schemas import ChunkRecord
from src.retrieval.bm25_retriever import search_bm25
from src.vector_store.chroma_store import search_chunks


def reciprocal_rank_fusion(
    vector_results: list[dict],
    bm25_results: list[dict],
    n_results: int = 5,
    rrf_k: int = 60,
) -> list[dict]:
    """
    Combine vector and BM25 rankings using RRF.
    """
    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero.")

    fused_scores = defaultdict(float)
    chunk_details = {}

    retrieval_lists = [vector_results, bm25_results]

    for results in retrieval_lists:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            fused_scores[chunk_id] += 1 / (rrf_k + rank)

            if chunk_id not in chunk_details:
                chunk_details[chunk_id] = result

    ranked_chunks = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True,
    )

    final_results = []

    for chunk_id in ranked_chunks[:n_results]:
        result = chunk_details[chunk_id].copy()

        result["rrf_score"] = fused_scores[chunk_id]

        final_results.append(result)

    return final_results


def search_hybrid(
    query: str,
    chunks: list[ChunkRecord],
    bm25_index: BM25Okapi,
    n_results: int = 5,
) -> list[dict]:
    """Retrieve using vector search and BM25, then fuse rankings."""

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    if not chunks:
        return []

    candidate_count = len(chunks)

    vector_results = search_chunks(
        query=query,
        n_results=candidate_count,
    )

    bm25_results = search_bm25(
        query=query,
        chunks=chunks,
        bm25_index=bm25_index,
        n_results=candidate_count,
    )

    return reciprocal_rank_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        n_results=n_results,
    )
