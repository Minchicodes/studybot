
import math


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Fraction of the top-k retrieved items that are relevant."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not retrieved_ids:
        return 0.0

    top_k = retrieved_ids[:k]

    relevant_count = sum(
        item_id in relevant_ids
        for item_id in top_k
    )

    return relevant_count / k


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Fraction of all relevant items retrieved in the top-k."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]

    relevant_count = sum(
        item_id in relevant_ids
        for item_id in top_k
    )

    return relevant_count / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    """Reciprocal rank of the first relevant retrieved item."""

    for rank, item_id in enumerate(retrieved_ids, start=1):
        if item_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def dcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Discounted cumulative gain at k using binary relevance."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    dcg = 0.0

    for rank, item_id in enumerate(retrieved_ids[:k], start=1):
        relevance = int(item_id in relevant_ids)

        dcg += relevance / math.log2(rank + 1)

    return dcg


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Normalized discounted cumulative gain at k."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant_ids:
        return 0.0

    actual_dcg = dcg_at_k(
        retrieved_ids=retrieved_ids,
        relevant_ids=relevant_ids,
        k=k,
    )

    ideal_retrieved = list(relevant_ids)[:k]

    ideal_dcg = dcg_at_k(
        retrieved_ids=ideal_retrieved,
        relevant_ids=relevant_ids,
        k=k,
    )

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg
