import re

from rank_bm25 import BM25Okapi

from src.ingestion.schemas import ChunkRecord

def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase word tokens.
    """
    return re.findall(r"\b\w+\b", text.lower())

def build_bm25_index(
    chunks: list[ChunkRecord],
) -> BM25Okapi:
    """
    Build a BM25 index from document chunks.
    """
    if not chunks:
        raise ValueError("Cannot build BM25 index from empty chunks.")

    tokenized_corpus = [
        tokenize(chunk.content)
        for chunk in chunks
    ]

    return BM25Okapi(tokenized_corpus)

def search_bm25(
    query: str,
    chunks: list[ChunkRecord],
    bm25_index: BM25Okapi,
    n_results: int = 5,
) -> list[dict]:
    """Retrieve the most relevant chunks using BM25."""

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    if not chunks:
        return []

    query_tokens = tokenize(query)
    scores = bm25_index.get_scores(query_tokens)

    ranked_indices = scores.argsort()[::-1][:n_results]

    results = []

    for index in ranked_indices:
        chunk = chunks[index]

        # Standardize metadata with the ChromaDB result format.
        metadata = {
            **chunk.metadata,
            "document_id": chunk.document_id,
            "document_name": chunk.document_name,
            "document_type": chunk.document_type,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
        }

        results.append({
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "document_name": chunk.document_name,
            "page_number": chunk.page_number,
            "content": chunk.content,
            "metadata": metadata,
            "bm25_score": float(scores[index]),
        })

    return results

