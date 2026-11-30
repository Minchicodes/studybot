
import pytest

from src.generation.prompt_builder import build_prompt


@pytest.fixture
def sample_context():
    return """
Source: ML.pdf
Page: 2
Content:
Regression predicts continuous values.
"""


def test_prompt_contains_question(sample_context):
    prompt = build_prompt(
        query="What is regression?",
        context=sample_context,
    )

    assert "What is regression?" in prompt


def test_prompt_contains_context(sample_context):
    prompt = build_prompt(
        query="What is regression?",
        context=sample_context,
    )

    assert sample_context.strip() in prompt


def test_prompt_contains_grounding_instructions(sample_context):
    prompt = build_prompt(
        query="What is regression?",
        context=sample_context,
    )

    assert "using only the information" in prompt
    assert "not supported by the context" in prompt


def test_prompt_contains_answer_section(sample_context):
    prompt = build_prompt(
        query="What is regression?",
        context=sample_context,
    )

    assert "Answer:" in prompt


def test_empty_query_raises_error(sample_context):
    with pytest.raises(ValueError):
        build_prompt(query="", context=sample_context)


def test_empty_context_raises_error():
    with pytest.raises(ValueError):
        build_prompt(query="What is regression?", context="")


def test_whitespace_query_raises_error(sample_context):
    with pytest.raises(ValueError):
        build_prompt(query="   ", context=sample_context)
