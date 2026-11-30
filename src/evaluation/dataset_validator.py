
import json
from pathlib import Path

from src.evaluation.schemas import EvaluationQuestion
from src.ingestion.schemas import ChunkRecord


def validate_candidate_dataset(
    input_path: str | Path,
    chunks: list[ChunkRecord],
    valid_output_path: str | Path | None = None,
    report_output_path: str | Path | None = None,
) -> dict:
    """
    Validate candidate questions against the active corpus.

    This performs structural and source-provenance validation.
    It does NOT establish semantic correctness or human verification.
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Candidate dataset not found: {input_path}"
        )

    if not chunks:
        raise ValueError(
            "Cannot validate candidates without active corpus chunks."
        )

    valid_output_path = (
        Path(valid_output_path)
        if valid_output_path
        else input_path.with_name("validated_candidates.jsonl")
    )

    report_output_path = (
        Path(report_output_path)
        if report_output_path
        else input_path.with_name("review_report.json")
    )

    # Build lookup of active corpus chunks.
    chunk_lookup = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    if len(chunk_lookup) != len(chunks):
        raise ValueError(
            "Active corpus contains duplicate chunk IDs."
        )

    valid_questions = []
    issues = []
    seen_question_ids = set()

    total_records = 0

    with input_path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            total_records += 1

            try:
                raw_record = json.loads(line)

                question = EvaluationQuestion.model_validate(
                    raw_record
                )

            except (json.JSONDecodeError, ValueError) as exc:
                issues.append({
                    "line": line_number,
                    "question_id": None,
                    "error": f"Invalid question record: {exc}",
                })
                continue

            question_id = question.question_id

            # Check question ID uniqueness.
            if question_id in seen_question_ids:
                issues.append({
                    "line": line_number,
                    "question_id": question_id,
                    "error": "Duplicate question ID.",
                })
                continue

            seen_question_ids.add(question_id)

            # Unanswerable records are validated by the Pydantic
            # schema, which checks their empty evidence fields.
            if not question.answerable:
                issues.append({
                    "line": line_number,
                    "question_id": question_id,
                    "error": (
                        "Unanswerable candidate requires full-corpus "
                        "screening and human verification."
                    ),
                    "status": "pending_verification",
                })
                continue

            # Every supporting chunk must exist in the active corpus.
            unknown_ids = [
                source_id
                for source_id in question.source_chunk_ids
                if source_id not in chunk_lookup
            ]

            if unknown_ids:
                issues.append({
                    "line": line_number,
                    "question_id": question_id,
                    "error": "Unknown source chunk IDs.",
                    "unknown_source_ids": unknown_ids,
                })
                continue

            supporting_chunks = [
                chunk_lookup[source_id]
                for source_id in question.source_chunk_ids
            ]

            # Derive actual evidence pages from source chunks.
            actual_pages = {
                (chunk.document_id, chunk.page_number)
                for chunk in supporting_chunks
            }

            declared_pages = {
                (page.document_id, page.page_number)
                for page in question.relevant_pages
            }

            # Ensure page references match source chunk evidence.
            if actual_pages != declared_pages:
                issues.append({
                    "line": line_number,
                    "question_id": question_id,
                    "error": (
                        "Relevant page references do not match "
                        "the supporting source chunks."
                    ),
                })
                continue

            # Ensure document names match the active corpus.
            page_name_lookup = {
                (chunk.document_id, chunk.page_number):
                    chunk.document_name
                for chunk in supporting_chunks
            }

            incorrect_names = [
                page
                for page in question.relevant_pages
                if page.document_name
                != page_name_lookup.get(
                    (page.document_id, page.page_number)
                )
            ]

            if incorrect_names:
                issues.append({
                    "line": line_number,
                    "question_id": question_id,
                    "error": "Document name mismatch in page references.",
                })
                continue

            # Comparison questions require multiple source chunks.
            if question.question_type == "comparison":
                if len(set(question.source_chunk_ids)) < 2:
                    issues.append({
                        "line": line_number,
                        "question_id": question_id,
                        "error": (
                            "Comparison question requires "
                            "at least two distinct source chunks."
                        ),
                    })
                    continue

            # Multi-chunk questions require evidence from
            # at least two distinct document pages.
            if question.question_type == "multi_chunk":
                if len(actual_pages) < 2:
                    issues.append({
                        "line": line_number,
                        "question_id": question_id,
                        "error": (
                            "Multi-chunk question requires "
                            "evidence from at least two distinct pages."
                        ),
                    })
                    continue

            valid_questions.append(question)

    # Save structurally valid candidates.
    valid_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with valid_output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for question in valid_questions:
            file.write(
                json.dumps(
                    question.model_dump(),
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Create validation report.
    report = {
        "input_file": str(input_path),
        "total_records": total_records,
        "valid_candidates": len(valid_questions),
        "invalid_candidates": len(issues),
        "validation_passed": len(issues) == 0,
        "issues": issues,
    }

    report_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with report_output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 60)
    print("DATASET VALIDATION SUMMARY")
    print("=" * 60)
    print(f"Total records:       {total_records}")
    print(f"Valid candidates:    {len(valid_questions)}")
    print(f"Invalid candidates:  {len(issues)}")
    print(f"Validation passed:   {report['validation_passed']}")
    print(f"Validated output:    {valid_output_path}")
    print(f"Validation report:   {report_output_path}")

    return report
