
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


QuestionType = Literal[
    "factual",
    "conceptual",
    "comparison",
    "multi_chunk",
    "unanswerable",
]


class PageReference(BaseModel):
    """A page containing evidence relevant to a question."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_name: str
    page_number: int = Field(ge=1)


class EvaluationQuestion(BaseModel):
    """One evaluation question and its ground truth."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str = Field(min_length=10)
    question_type: QuestionType

    answerable: bool

    reference_answer: str | None = None

    relevant_pages: list[PageReference] = Field(
        default_factory=list
    )

    source_chunk_ids: list[str] = Field(
        default_factory=list
    )

    verified: bool = False

    unanswerable_reason: str | None = None

    @model_validator(mode="after")
    def validate_ground_truth(self):

        if self.answerable:
            if not self.reference_answer:
                raise ValueError(
                    "Answerable questions need a reference answer."
                )

            if not self.relevant_pages:
                raise ValueError(
                    "Answerable questions need relevant pages."
                )

            if self.question_type == "unanswerable":
                raise ValueError(
                    "Unanswerable type cannot have answerable=True."
                )

        else:
            if self.reference_answer is not None:
                raise ValueError(
                    "Unanswerable questions must have "
                    "reference_answer=None."
                )

            if self.relevant_pages or self.source_chunk_ids:
                raise ValueError(
                    "Unanswerable questions cannot have "
                    "supporting evidence."
                )

            if self.question_type != "unanswerable":
                raise ValueError(
                    "Unanswerable questions must use "
                    "question_type='unanswerable'."
                )

            if not self.unanswerable_reason:
                raise ValueError(
                    "Unanswerable questions need a reason."
                )

        return self


class EvaluationDataset(BaseModel):
    """Metadata and records for an evaluation dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    dataset_version: str
    questions: list[EvaluationQuestion]

    @model_validator(mode="after")
    def validate_unique_question_ids(self):

        ids = [
            question.question_id
            for question in self.questions
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate question IDs found."
            )

        return self
