
import json
from pathlib import Path

from src.evaluation.schemas import EvaluationQuestion
from src.indexing.index_manager import (
    DEFAULT_MANIFEST_PATH,
    load_active_corpus_chunks,
)
from src.indexing.manifest_store import load_manifest
from src.rag_pipeline import answer_question
from src.retrieval.bm25_retriever import build_bm25_index


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "candidates_semantic_pairs.jsonl"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "generation_responses.jsonl"
)

CHUNKS_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "chunks"


def load_questions(path: Path) -> list[EvaluationQuestion]:
    questions = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                question = EvaluationQuestion.model_validate(json.loads(line))

                if question.answerable:
                    questions.append(question)

    return questions


def main():
    questions = load_questions(DATASET_PATH)

    manifest = load_manifest(DEFAULT_MANIFEST_PATH)

    chunks = load_active_corpus_chunks(
        manifest=manifest,
        chunks_directory=CHUNKS_DIRECTORY,
    )

    bm25_index = build_bm25_index(chunks)

    # Resume from previously completed questions.
    completed_ids = set()

    if OUTPUT_PATH.exists():
        with OUTPUT_PATH.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    record = json.loads(line)
                    completed_ids.add(record["question_id"])

    remaining = [
        question
        for question in questions
        if question.question_id not in completed_ids
    ]

    print(f"Total questions: {len(questions)}")
    print(f"Already completed: {len(completed_ids)}")
    print(f"Remaining: {len(remaining)}")

    with OUTPUT_PATH.open("a", encoding="utf-8") as output_file:

        for index, question in enumerate(remaining, start=1):

            print(
                f"\nGenerating {index}/{len(remaining)}: "
                f"{question.question_id}"
            )

            try:
                result = answer_question(
                    query=question.question,
                    chunks=chunks,
                    bm25_index=bm25_index,
                )

                retrieved_chunks = result["retrieved_chunks"]

                record = {
                    "question_id": question.question_id,
                    "question": question.question,
                    "question_type": question.question_type,
                    "reference_answer": question.reference_answer,
                    "answer": result["answer"],
                    "contexts": [
                        chunk["content"]
                        for chunk in retrieved_chunks
                    ],
                    "retrieved_sources": [
                        {
                            "document_id": chunk["metadata"]["document_id"],
                            "document_name": chunk["metadata"]["document_name"],
                            "page_number": chunk["metadata"]["page_number"],
                        }
                        for chunk in retrieved_chunks
                    ],
                    "relevant_pages": [
                        page.model_dump()
                        for page in question.relevant_pages
                    ],
                    "verified": question.verified,
                }

                output_file.write(json.dumps(record) + "\n")
                output_file.flush()

                print("Saved successfully.")

            
            except Exception as exc:
                    error_message = str(exc)

                    print(f"Failed {question.question_id}: {error_message}")

                    if "429" in error_message or "RESOURCE_EXHAUSTED" in error_message:
                        print("Gemini quota exhausted. Stopping evaluation.")
                        break


if __name__ == "__main__":
    main()
