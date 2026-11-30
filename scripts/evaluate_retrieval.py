
import json
from pathlib import Path
from statistics import mean

from src.evaluation.retrieval_evaluator import evaluate_retrieval
from src.evaluation.schemas import EvaluationQuestion
from src.indexing.index_manager import (
    DEFAULT_MANIFEST_PATH,
    load_active_corpus_chunks,
)
from src.indexing.manifest_store import load_manifest
from src.retrieval.bm25_retriever import (
    build_bm25_index,
    search_bm25,
)
from src.retrieval.hybrid_retriever import search_hybrid
from src.retrieval.cross_encoder import rerank_results
from src.vector_store.chroma_store import search_chunks


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "chunks"

EVALUATION_DATASET = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "candidates_semantic_pairs.jsonl"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "retrieval_results.json"
)

K_VALUES = (3, 5, 10)


def load_evaluation_questions(
    input_path: Path,
) -> list[EvaluationQuestion]:

    questions = []

    with input_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            question = EvaluationQuestion.model_validate(
                json.loads(line)
            )

            if question.answerable:
                questions.append(question)

    return questions


def summarize_results(results: list[dict]) -> dict:
    """Calculate mean metrics across evaluation questions."""

    if not results:
        return {}

    metric_names = [
        key
        for key in results[0]
        if key.startswith(("precision@", "recall@", "ndcg@"))
        or key == "reciprocal_rank"
    ]

    return {
        metric: round(
            mean(result[metric] for result in results),
            4,
        )
        for metric in metric_names
    }


def main():

    print("Loading active corpus...")

    manifest = load_manifest(DEFAULT_MANIFEST_PATH)

    chunks = load_active_corpus_chunks(
        manifest=manifest,
        chunks_directory=CHUNKS_DIRECTORY,
    )

    print(f"Active chunks: {len(chunks)}")

    print("Building BM25 index...")

    bm25_index = build_bm25_index(chunks)

    print("Loading evaluation questions...")

    questions = load_evaluation_questions(
        EVALUATION_DATASET
    )

    print(f"Evaluation questions: {len(questions)}")

    # Strategy A: Vector search
    def vector_retrieval(query, top_k):
        return search_chunks(
            query=query,
            n_results=top_k,
        )

    # Strategy B: BM25
    def bm25_retrieval(query, top_k):
        return search_bm25(
            query=query,
            chunks=chunks,
            bm25_index=bm25_index,
            n_results=top_k,
        )

    # Strategy C: Hybrid RRF
    def hybrid_retrieval(query, top_k):
        return search_hybrid(
            query=query,
            chunks=chunks,
            bm25_index=bm25_index,
            n_results=top_k,
        )

    # Strategy D: Hybrid + cross-encoder
    def reranked_retrieval(query, top_k):
        hybrid_results = search_hybrid(
            query=query,
            chunks=chunks,
            bm25_index=bm25_index,
            n_results=20,
        )

        return rerank_results(
            query=query,
            candidates=hybrid_results,
            top_n=top_k,
        )

    strategies = {
        "vector": vector_retrieval,
        "bm25": bm25_retrieval,
        "hybrid": hybrid_retrieval,
        "hybrid_reranker": reranked_retrieval,
    }

    experiment_results = {}

    for strategy_name, retrieve in strategies.items():

        print(f"\nEvaluating: {strategy_name}")

        results = evaluate_retrieval(
            questions=questions,
            chunks=chunks,
            retrieve=retrieve,
            k_values=K_VALUES,
        )

        summary = summarize_results(results)

        experiment_results[strategy_name] = {
            "summary": summary,
            "question_results": results,
        }

        print(summary)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            experiment_results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("RETRIEVAL EVALUATION COMPLETED")
    print("=" * 60)
    print(f"Questions evaluated: {len(questions)}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
