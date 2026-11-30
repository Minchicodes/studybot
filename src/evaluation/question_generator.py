
import json
import re

from src.ingestion.schemas import ChunkRecord
from src.generation.llm_client import generate_answer

from src.evaluation.prompts import (
    build_question_generation_prompt,
)

from src.evaluation.schemas import (
    EvaluationQuestion,
    PageReference,
)

from src.evaluation.prompts import (
    build_question_generation_prompt,
    build_unanswerable_question_prompt,
)


def _parse_json_response(response: str) -> dict:
    """Parse Gemini's JSON response."""

    cleaned = response.strip()

    # Handle accidental Markdown code fences.
    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Gemini returned invalid JSON."
        ) from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            "Gemini response must be a JSON object."
        )

    if not isinstance(parsed.get("questions"), list):
        raise ValueError(
            "Gemini response must contain a questions list."
        )

    return parsed


def generate_candidate_questions(
    chunks: list[ChunkRecord],
    question_type: str,
    num_questions: int,
    starting_index: int = 1,
) -> list[EvaluationQuestion]:
    """
    Generate source-grounded evaluation questions
    using Gemini.
    """
    allowed_types = {
        "factual",
        "conceptual",
        "comparison",
        "multi_chunk",
}

    if question_type not in allowed_types:
        raise ValueError(
            f"Unsupported question type: {question_type}"
        )

    if num_questions <= 0:
        raise ValueError("num_questions must be greater than zero.")

    if starting_index < 1:
        raise ValueError("starting_index must be at least 1.")
    if not chunks:
        raise ValueError(
            "Cannot generate questions without chunks."
        )

    # Map actual chunk IDs to their source records.
    chunk_lookup = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    if len(chunk_lookup) != len(chunks):
        raise ValueError(
            "Duplicate chunk IDs found in source passages."
        )

    # Prepare source passages for Gemini.
    source_passages = [
        {
            "source_id": chunk.chunk_id,
            "document_name": chunk.document_name,
            "page_number": chunk.page_number,
            "content": chunk.content,
        }
        for chunk in chunks
    ]

    # Build prompt and call existing Gemini client.
    prompt = build_question_generation_prompt(
        question_type=question_type,
        num_questions=num_questions,
        source_passages=source_passages,
    )

    response = generate_answer(prompt)

    parsed_response = _parse_json_response(response)

    generated_questions = []

    for index, item in enumerate(
        parsed_response["questions"],
        start=starting_index,
    ):

        if not isinstance(item, dict):
            continue

        # Ensure Gemini returned the requested type.
        if item.get("question_type") != question_type:
            continue

      

        # Remove duplicate source IDs while preserving order.
        source_ids = item.get("supporting_source_ids")

        if not isinstance(source_ids, list) or not source_ids:
            continue

        # Every source ID must be a non-empty string.
        if not all(
            isinstance(source_id, str) and source_id.strip()
            for source_id in source_ids
        ):
            continue

        # Normalize whitespace and remove duplicates.
        source_ids = list(
            dict.fromkeys(source_id.strip() for source_id in source_ids)
        )

        # Reject invented source IDs.
        if any(source_id not in chunk_lookup for source_id in source_ids):
            continue


        # Comparison and multi-chunk questions need
        # evidence from multiple source passages.
        if question_type in {"comparison", "multi_chunk"}:
            if len(source_ids) < 2:
                continue

        supporting_chunks = [
            chunk_lookup[source_id]
            for source_id in source_ids
        ]

        # Multi-chunk reasoning must involve distinct pages.
        if question_type == "multi_chunk":
            distinct_pages = {
                (
                    chunk.document_id,
                    chunk.page_number,
                )
                for chunk in supporting_chunks
            }

            if len(distinct_pages) < 2:
                continue

        # Resolve source IDs into actual page references.
        relevant_pages = []

        seen_pages = set()

        for chunk in supporting_chunks:
            page_key = (
                chunk.document_id,
                chunk.page_number,
            )

            if page_key in seen_pages:
                continue

            seen_pages.add(page_key)

            relevant_pages.append(
                PageReference(
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                )
            )

        try:
            question = item.get("question")
            reference_answer = item.get("reference_answer")

            if not isinstance(question, str) or not question.strip():
                continue

            if not isinstance(reference_answer, str) or not reference_answer.strip():
                continue
            evaluation_question = EvaluationQuestion(
                question_id=f"CAND-{index:04d}",
                question=question.strip(),
                question_type=question_type,
                answerable=True,
                reference_answer=reference_answer.strip(),
                relevant_pages=relevant_pages,
                source_chunk_ids=source_ids,
                verified=False,
            )

        except (ValueError, TypeError, KeyError, AttributeError):
            continue

        generated_questions.append(evaluation_question)

    return generated_questions


def generate_unanswerable_candidates(
    document_name: str,
    corpus_topics: list[str],
    num_questions: int,
    starting_index: int = 1,
) -> list[EvaluationQuestion]:
    """
    Generate candidate questions that may be unanswerable
    using the active document corpus.

    These candidates must undergo full-corpus screening
    and human verification before acceptance.
    """

    if not document_name.strip():
        raise ValueError("document_name cannot be empty.")

    if not corpus_topics:
        raise ValueError("corpus_topics cannot be empty.")

    if num_questions <= 0:
        raise ValueError("num_questions must be greater than zero.")

    if starting_index < 1:
        raise ValueError("starting_index must be at least 1.")

    prompt = build_unanswerable_question_prompt(
        document_name=document_name,
        num_questions=num_questions,
        corpus_topics=corpus_topics,
    )

    response = generate_answer(prompt)

    parsed_response = _parse_json_response(response)

    generated_questions = []

    for index, item in enumerate(
        parsed_response["questions"],
        start=starting_index,
    ):
        if not isinstance(item, dict):
            continue

        question_text = item.get("question")
        reason = item.get("unanswerable_reason")

        if not isinstance(question_text, str) or not question_text.strip():
            continue

        if not isinstance(reason, str) or not reason.strip():
            continue

        try:
            question = EvaluationQuestion(
                question_id=f"CAND-{index:04d}",
                question=question_text.strip(),
                question_type="unanswerable",
                answerable=False,
                reference_answer=None,
                relevant_pages=[],
                source_chunk_ids=[],
                verified=False,
                unanswerable_reason=reason.strip(),
            )

        except (ValueError, TypeError):
            continue

        generated_questions.append(question)

    return generated_questions
