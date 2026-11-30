
from collections.abc import Callable

from src.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
)
from src.evaluation.schemas import EvaluationQuestion
from src.ingestion.schemas import ChunkRecord


def _get_page_id(chunk: ChunkRecord) -> str:
    """Create a stable page-level relevance identifier."""

    return f"{chunk.document_id}:page-{chunk.page_number}"


def _get_relevant_page_ids(
    question: EvaluationQuestion,
) -> set[str]:
    """Resolve ground-truth page references."""

    return {
        f"{page.document_id}:page-{page.page_number}"
        for page in question.relevant_pages
    }


def evaluate_retrieval(
    questions: list[EvaluationQuestion],
    chunks: list[ChunkRecord],
    retrieve: Callable[[str, int], list[dict]],
    k_values: tuple[int, ...] = (3, 5, 10),
) -> list[dict]:
    """
    Evaluate a retrieval strategy using page-level relevance.

    retrieve receives:
        query: question text
        top_k: number of chunks to retrieve

    It must return a ranked list of dictionaries containing
    a chunk_id field.
    """

    if not questions:
        raise ValueError("Evaluation questions cannot be empty.")

    if not chunks:
        raise ValueError("Active corpus chunks cannot be empty.")

    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("All k_values must be positive.")

    chunk_lookup = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    if len(chunk_lookup) != len(chunks):
        raise ValueError("Duplicate chunk IDs in active corpus.")

    results = []

    for question in questions:
        if not question.answerable:
            continue

        relevant_page_ids = _get_relevant_page_ids(question)

        max_k = max(k_values)

        retrieved_results = retrieve(
            question.question,
            max_k,
        )

        retrieved_page_ids = []
        seen_pages = set()

        for result in retrieved_results:
            chunk_id = result.get("chunk_id")

            chunk = chunk_lookup.get(chunk_id)

            if chunk is None:
                continue

            page_id = _get_page_id(chunk)

            if page_id in seen_pages:
                continue

            seen_pages.add(page_id)
            retrieved_page_ids.append(page_id)

        question_result = {
            "question_id": question.question_id,
            "question_type": question.question_type,
            "relevant_page_count": len(relevant_page_ids),
        }

        for k in k_values:
            question_result[f"precision@{k}"] = precision_at_k(
                retrieved_page_ids,
                relevant_page_ids,
                k,
            )

            question_result[f"recall@{k}"] = recall_at_k(
                retrieved_page_ids,
                relevant_page_ids,
                k,
            )

            question_result[f"ndcg@{k}"] = ndcg_at_k(
                retrieved_page_ids,
                relevant_page_ids,
                k,
            )

        question_result["reciprocal_rank"] = reciprocal_rank(
            retrieved_page_ids,
            relevant_page_ids,
        )

        results.append(question_result)

    return results
