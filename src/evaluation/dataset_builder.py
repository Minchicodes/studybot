
import json
from pathlib import Path

from src.evaluation.sampling import sample_pages
from src.evaluation.question_generator import (
    generate_candidate_questions,
)
from src.ingestion.schemas import ChunkRecord
from src.evaluation.sampling import (
    sample_pages,
    sample_related_page_pairs,
)


QUESTION_COUNTS = {
    "factual": 5,
    "conceptual": 5,
    "comparison": 4,
    "multi_chunk": 3,
}


def save_questions_jsonl(
    questions,
    output_path: str | Path,
) -> None:
    """
    Save evaluation question candidates as JSON Lines.

    Refuses to overwrite an existing file to protect
    previously generated candidates.
    """

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists():
        raise FileExistsError(
            f"Output file already exists: {output_path}. "
            "Choose a new output filename or archive "
            "the existing file before generating again."
        )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for question in questions:
            file.write(
                json.dumps(
                    question.model_dump(),
                    ensure_ascii=False,
                )
                + "\n"
            )



def build_candidate_dataset(
    chunks,
    output_path,
    samples_per_document=12,
):
    if not chunks:
        raise ValueError("Chunks cannot be empty.")

    if samples_per_document <= 0:
        raise ValueError(
            "samples_per_document must be positive."
        )

    output_path = Path(output_path)

    if output_path.exists():
        raise FileExistsError(
            f"Output file already exists: {output_path}"
        )

    # Random pages for factual, conceptual, and comparison.
    sampled_documents = sample_pages(
        chunks=chunks,
        samples_per_document=samples_per_document,
        seed=42,
    )

    # Semantically related page pairs for multi-chunk.
    related_page_pairs = sample_related_page_pairs(
        chunks=chunks,
        pairs_per_document=3,
        candidate_pool_size=30,
        seed=42,
    )

    all_candidates = []
    failures = []

    for document_id, document_chunks in sampled_documents.items():

        if not document_chunks:
            continue

        document_name = document_chunks[0].document_name

        # Generate ordinary question types from random pages.
        for question_type in (
            "factual",
            "conceptual",
            "comparison",
        ):
            count = QUESTION_COUNTS[question_type]

            try:
                candidates = generate_candidate_questions(
                    chunks=document_chunks,
                    question_type=question_type,
                    num_questions=count,
                    starting_index=len(all_candidates) + 1,
                )

                all_candidates.extend(candidates)

            except Exception as exc:
                failures.append({
                    "document_id": document_id,
                    "document_name": document_name,
                    "question_type": question_type,
                    "error": str(exc),
                })

        # Generate multi-chunk questions from individual page pairs.
        pairs = related_page_pairs.get(document_id, [])

        for pair_index, pair_chunks in enumerate(pairs, start=1):

            try:
                candidates = generate_candidate_questions(
                    chunks=pair_chunks,
                    question_type="multi_chunk",
                    num_questions=1,
                    starting_index=len(all_candidates) + 1,
                )

                all_candidates.extend(candidates)

            except Exception as exc:
                failures.append({
                    "document_id": document_id,
                    "document_name": document_name,
                    "question_type": "multi_chunk",
                    "pair_index": pair_index,
                    "error": str(exc),
                })

    # Assign globally unique candidate IDs.
    all_candidates = [
        question.model_copy(
            update={"question_id": f"CAND-{index:04d}"}
        )
        for index, question in enumerate(
            all_candidates,
            start=1,
        )
    ]

    save_questions_jsonl(
        all_candidates,
        output_path,
    )

    print("\nCANDIDATE GENERATION SUMMARY")
    print("-" * 50)
    print(f"Documents sampled: {len(sampled_documents)}")
    print(f"Related page pairs: {sum(len(pairs) for pairs in related_page_pairs.values())}")
    print(f"Candidates generated: {len(all_candidates)}")
    print(f"Generation failures: {len(failures)}")
    print(f"Output: {output_path}")

    if failures:
        print("\nGENERATION FAILURES")
        for failure in failures:
            print(failure)

    return all_candidates

