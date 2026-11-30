
import json


QUESTION_GENERATION_PROMPT = """
You are an expert educational assessment designer.

Your task is to generate evaluation questions using ONLY
the textbook passages supplied below.

These questions will be used to evaluate a Retrieval
Augmented Generation (RAG) system.

QUESTION TYPE:
{question_type}

NUMBER OF QUESTIONS:
{num_questions}

SOURCE PASSAGES:
{source_passages}

INSTRUCTIONS:

1. Every question must be answerable using the supplied
   source passages.

2. Every reference answer must be factually supported
   by those passages.

3. Do not use external knowledge.

4. Do not invent facts, definitions, formulas, examples,
   or supporting evidence.

5. Each question must be clear, self-contained, and
   unambiguous.

6. Avoid questions that simply copy a sentence from
   the source.

7. Questions should test understanding, not just
   recognition of exact wording.

8. Use only the supplied source IDs when identifying
   supporting evidence.

9. Do not invent source IDs.

10. Return fewer questions rather than generating
    unsupported questions.

QUESTION TYPE REQUIREMENTS:

- factual:
  Ask about a specific fact, definition, property,
  formula, or detail.

- conceptual:
  Test understanding of an idea, principle, or concept.
  The reference answer should explain the concept.

- comparison:
  Require comparison of at least two concepts.
  Both concepts must be supported by the supplied passages.


- multi_chunk:
  Generate questions that require synthesizing information
  from at least TWO DISTINCT DOCUMENT PAGES.

  Follow these requirements strictly:

  1. Identify related concepts, principles, formulas,
     definitions, or steps across different pages.

  2. The passages must have a meaningful conceptual
     relationship. They must NOT contain unrelated facts
     that can simply be combined into one question.

  3. Ask one integrated question that requires connecting
     the information from both pages to produce a
     complete answer.

  4. The reference answer must explicitly use evidence
     from every supporting page.

  5. Each supporting page must contribute essential
     information. If removing one page still allows the
     complete answer to be produced, reject the question.

  6. Cite at least one valid source chunk from each
     supporting page in supporting_source_ids.

  7. Do not generate two independent questions joined
     together using "and".

  8. Do not generate questions that can be answered using
     only one passage.

  9. Prefer relationships such as:
     - A definition on one page and its application on
       another.
     - A mathematical principle and its use in a proof.
     - An algorithm and its underlying theoretical
       justification.
     - A concept introduced in one section and extended
       in another.
     - Two stages of a process that must be understood
       together.

  10. If the supplied passages do not contain enough
      related information to create a genuinely
      multi-page question, return fewer questions.


OUTPUT REQUIREMENTS:

Return ONLY valid JSON.

Use exactly this structure:

{{
    "questions": [
        {{
            "question": "Question text",
            "question_type": "{question_type}",
            "reference_answer": "Evidence-supported answer",
            "supporting_source_ids": [
                "source_chunk_id_1",
                "source_chunk_id_2"
            ]
        }}
    ]
}}

Do not include Markdown fences or explanatory text.
"""


def build_question_generation_prompt(
    question_type: str,
    num_questions: int,
    source_passages: list[dict],
) -> str:
    """
    Build the Gemini question-generation prompt.
    """

    if num_questions <= 0:
        raise ValueError(
            "num_questions must be greater than zero."
        )

    if not source_passages:
        raise ValueError(
            "At least one source passage is required."
        )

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

    formatted_passages = json.dumps(
        source_passages,
        indent=2,
        ensure_ascii=False,
    )

    return QUESTION_GENERATION_PROMPT.format(
        question_type=question_type,
        num_questions=num_questions,
        source_passages=formatted_passages,
    )



def build_unanswerable_question_prompt(
    document_name: str,
    num_questions: int,
    corpus_topics: list[str],
) -> str:
    """
    Generate candidate questions about topics outside the active corpus.
    These candidates must subsequently be screened against the full corpus.
    """

    if not document_name.strip():
        raise ValueError("Document name cannot be empty.")

    if num_questions <= 0:
        raise ValueError("Number of questions must be positive.")

    if not corpus_topics:
        raise ValueError("Corpus topics cannot be empty.")

    topics_text = "\n".join(
        f"- {topic}" for topic in corpus_topics
    )

    template = """
You are generating candidate unanswerable evaluation questions
for a Retrieval-Augmented Generation (RAG) system.

The active corpus includes the following reference document:
{document_name}

The following topics are covered by the ACTIVE CORPUS:

{corpus_topics}

Generate exactly {num_questions} distinct questions about
specific topics that are NOT covered by the active corpus.

Generation requirements:

1. Questions must be clear, realistic, and sufficiently specific.

2. Questions must require information that is absent from
   the listed corpus topics.

3. Do not generate questions that are alternative phrasings,
   extensions, or applications of covered topics.

4. Avoid questions answerable through general mathematical,
   statistical, scientific, or programming knowledge.

5. Prefer questions requiring specific domain knowledge,
   named methods, systems, standards, algorithms, or concepts
   outside the covered topics.

6. Questions must not contain their own answers or assume
   information that is already provided in the question.

7. Generate distinct questions rather than several variations
   of the same underlying concept.

8. For each question, provide a concise explanation of why
   the listed corpus topics do not cover the requested information.

IMPORTANT:
- These are candidate questions, not confirmed unanswerable questions.
- Do not claim that the entire corpus has been searched.
- Do not provide answers.
- Do not include questions about topics already listed.

Return ONLY valid JSON in this format:

{{
    "questions": [
        {{
            "question": "Question text",
            "unanswerable_reason": "Why the listed corpus topics do not cover the requested information"
        }}
    ]
}}
"""

    return template.format(
        document_name=document_name,
        num_questions=num_questions,
        corpus_topics=topics_text,
    )

