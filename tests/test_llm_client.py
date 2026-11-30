
from unittest.mock import MagicMock, patch

import pytest

from src.generation.llm_client import generate_answer


@patch("src.generation.llm_client.genai.Client")
def test_generate_answer_returns_response(mock_client):
    mock_instance = MagicMock()
    mock_instance.models.generate_content.return_value.text = (
        "Regression predicts continuous values."
    )
    mock_client.return_value = mock_instance

    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        answer = generate_answer("What is regression?")

    assert answer == "Regression predicts continuous values."
    mock_instance.close.assert_called_once()


@patch("src.generation.llm_client.genai.Client")
def test_generate_answer_uses_configured_model(mock_client):
    mock_instance = MagicMock()
    mock_instance.models.generate_content.return_value.text = "Test answer"
    mock_client.return_value = mock_instance

    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        generate_answer("What is regression?")

    mock_instance.models.generate_content.assert_called_once()


def test_empty_prompt_raises_error():
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        generate_answer("   ")


@patch("src.generation.llm_client.genai.Client")
def test_missing_api_key_raises_error(mock_client):
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            generate_answer("What is regression?")

    mock_client.assert_not_called()


@patch("src.generation.llm_client.genai.Client")
def test_empty_response_raises_error(mock_client):
    mock_instance = MagicMock()
    mock_instance.models.generate_content.return_value.text = None
    mock_client.return_value = mock_instance

    with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
        with pytest.raises(ValueError, match="empty response"):
            generate_answer("What is regression?")

    mock_instance.close.assert_called_once()
