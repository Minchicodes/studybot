from rank_bm25 import BM25Okapi

from src.retrieval.hybrid_retriever import search_hybrid
from src.retrieval.cross_encoder import rerank_results

from src.generation.context_builder import build_context
from src.generation.prompt_builder import build_prompt
from src.generation.llm_client import generate_answer


def answer_question(
    query: str,
    chunks: list,
    bm25_index: BM25Okapi | None,
) -> dict:
    """Execute the complete RAG pipeline."""

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not chunks or bm25_index is None:
        return {
            "question": query,
            "answer": "There are no indexed documents available. Please index your corpus first.",
            "sources": [],
            "retrieved_chunks": [],
        }

    # 1. Hybrid retrieval
    hybrid_results = search_hybrid(
        query=query,
        chunks=chunks,
        bm25_index=bm25_index,
        n_results=20,
    )

    # 2. Cross-encoder reranking
    reranked_results = rerank_results(
        query=query,
        candidates=hybrid_results,
        top_n=5,
    )

    # 3. Handle no relevant results
    if not reranked_results:
        return {
            "question": query,
            "answer": "I couldn't find relevant information in the indexed documents.",
            "sources": [],
            "retrieved_chunks": [],
        }

    # 4. Build context
    context = build_context(reranked_results)

    # 5. Build prompt
    prompt = build_prompt(
        query=query,
        context=context,
    )

    # 6. Generate answer
    answer = generate_answer(prompt)

    # 7. Extract unique source references
    sources = []
    seen_sources = set()

    for result in reranked_results:
        metadata = result["metadata"]

        source = (
            metadata["document_name"],
            metadata["page_number"],
        )

        if source not in seen_sources:
            seen_sources.add(source)
            sources.append({
                "document_name": source[0],
                "page_number": source[1],
            })

    return {
        "question": query,
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": reranked_results,
    }