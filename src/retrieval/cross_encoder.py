
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model = None


def get_cross_encoder() -> CrossEncoder:
    """Load the cross-encoder once and reuse it."""
    global _model

    if _model is None:
        _model = CrossEncoder(MODEL_NAME)

    return _model


def rerank_results(
    query: str,
    candidates: list[dict],
    top_n: int = 5,
) -> list[dict]:
    """
    Rerank retrieved chunks using a cross-encoder.

    Returns the highest-scoring candidates in relevance order.
    """
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    if not candidates:
        return []

    model = get_cross_encoder()

    pairs = [
        (query, candidate["content"])
        for candidate in candidates
    ]

    scores = model.predict(pairs)

    ranked_results = []

    for candidate, score in zip(candidates, scores):
        result = candidate.copy()
        result["reranker_score"] = float(score)
        ranked_results.append(result)

    ranked_results.sort(
        key=lambda result: result["reranker_score"],
        reverse=True,
    )

    for rank, result in enumerate(ranked_results[:top_n], start=1):
        result["rerank_rank"] = rank

    return ranked_results[:top_n]
