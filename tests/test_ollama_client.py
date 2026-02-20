from unittest.mock import Mock, patch

from pensive_ai_pipeline.llm.ollama_client import OllamaClient


def test_ollama_payload_and_response() -> None:
    client = OllamaClient(base_url="http://localhost:11434", model="llama3.1:8b")
    messages = [{"role": "user", "content": "hello"}]

    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {"message": {"content": "cleaned draft"}}

    with patch("pensive_ai_pipeline.llm.ollama_client.requests.post", return_value=mock_response) as post:
        content = client.chat(messages)

    assert content == "cleaned draft"
    assert post.call_count == 1
    called_kwargs = post.call_args.kwargs
    assert called_kwargs["json"]["model"] == "llama3.1:8b"
    assert called_kwargs["json"]["messages"] == messages
    assert called_kwargs["json"]["stream"] is False
