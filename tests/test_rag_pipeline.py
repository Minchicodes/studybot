
from unittest.mock import patch

import pytest

from src.rag_pipeline import answer_question


@pytest.fixture
def sample_chunks():
    return ["chunk-1", "chunk-2"]


@pytest.fixture
def sample_results():
    return [
        {
            "chunk_id": "chunk-1",
            "content": "Regression predicts continuous values.",
            "metadata": {
                "document_name": "ML.pdf",
                "page_number": 2,
            },
        },
        {
            "chunk_id": "chunk-2",
            "content": "Linear regression uses a linear function.",
            "metadata": {
                "document_name": "ML.pdf",
                "page_number": 4,
            },
        },
    ]


@patch("src.rag_pipeline.generate_answer")
@patch("src.rag_pipeline.build_prompt")
@patch("src.rag_pipeline.build_context")
@patch("src.rag_pipeline.rerank_results")
@patch("src.rag_pipeline.search_hybrid")
def test_answer_question_success(
    mock_search,
    mock_rerank,
    mock_context,
    mock_prompt,
    mock_generate,
    sample_chunks,
    sample_results,
):
    mock_search.return_value = sample_results
    mock_rerank.return_value = sample_results
    mock_context.return_value = "Formatted context"
    mock_prompt.return_value = "Complete prompt"
    mock_generate.return_value = "Regression predicts continuous values."

    result = answer_question(
        query="What is regression?",
        chunks=sample_chunks,
        bm25_index="fake-index",
    )

    assert result["question"] == "What is regression?"
    assert result["answer"] == "Regression predicts continuous values."
    assert len(result["sources"]) == 2
    assert len(result["retrieved_chunks"]) == 2

    mock_search.assert_called_once()
    mock_rerank.assert_called_once()
    mock_context.assert_called_once_with(sample_results)
    mock_generate.assert_called_once_with("Complete prompt")


@patch("src.rag_pipeline.generate_answer")
@patch("src.rag_pipeline.build_prompt")
@patch("src.rag_pipeline.build_context")
@patch("src.rag_pipeline.rerank_results")
@patch("src.rag_pipeline.search_hybrid")
def test_no_results_returns_fallback(
    mock_search,
    mock_rerank,
    mock_context,
    mock_prompt,
    mock_generate,
    sample_chunks,
):
    mock_search.return_value = []
    mock_rerank.return_value = []

    result = answer_question(
        query="What is regression?",
        chunks=sample_chunks,
        bm25_index="fake-index",
    )

    assert result["sources"] == []
    assert result["retrieved_chunks"] == []
    assert "couldn't find relevant information" in result["answer"]

    mock_generate.assert_not_called()
    mock_context.assert_not_called()
    mock_prompt.assert_not_called()


def test_empty_query_raises_error(sample_chunks):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        answer_question(
            query="   ",
            chunks=sample_chunks,
            bm25_index="fake-index",
        )


@patch("src.rag_pipeline.generate_answer")
@patch("src.rag_pipeline.build_prompt")
@patch("src.rag_pipeline.build_context")
@patch("src.rag_pipeline.rerank_results")
@patch("src.rag_pipeline.search_hybrid")
def test_duplicate_sources_are_removed(
    mock_search,
    mock_rerank,
    mock_context,
    mock_prompt,
    mock_generate,
    sample_chunks,
):
    results = [
        {
            "chunk_id": "chunk-1",
            "content": "First chunk",
            "metadata": {
                "document_name": "ML.pdf",
                "page_number": 2,
            },
        },
        {
            "chunk_id": "chunk-2",
            "content": "Second chunk",
            "metadata": {
                "document_name": "ML.pdf",
                "page_number": 2,
            },
        },
    ]

    mock_search.return_value = results
    mock_rerank.return_value = results
    mock_context.return_value = "Context"
    mock_prompt.return_value = "Prompt"
    mock_generate.return_value = "Answer"

    result = answer_question(
        query="What is regression?",
        chunks=sample_chunks,
        bm25_index="fake-index",
    )

    assert result["sources"] == [
        {
            "document_name": "ML.pdf",
            "page_number": 2,
        }
    ]
