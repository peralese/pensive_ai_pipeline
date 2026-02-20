from __future__ import annotations

import time
from typing import Any

try:
    import requests
except ModuleNotFoundError:  # pragma: no cover - allows CLI help pre-install
    requests = None  # type: ignore[assignment]


class OllamaClientError(RuntimeError):
    """Raised when Ollama interactions fail."""


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: int = 120,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds

    def _build_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "model": self._model,
            "messages": messages,
            "stream": False,
        }

    def chat(self, messages: list[dict[str, str]]) -> str:
        if requests is None:
            raise OllamaClientError(
                "requests package is not installed. Run: pip install -r requirements.txt"
            )
        payload = self._build_payload(messages)
        url = f"{self._base_url}/api/chat"
        last_error: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                response = requests.post(
                    url,
                    json=payload,
                    timeout=self._timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
                content = data.get("message", {}).get("content", "").strip()
                if not content:
                    raise OllamaClientError("Ollama returned an empty response.")
                return content
            except (requests.RequestException, ValueError, OllamaClientError) as exc:
                last_error = exc
                if attempt < self._max_retries:
                    time.sleep(self._backoff_seconds * attempt)
                continue

        raise OllamaClientError(f"Ollama request failed after retries: {last_error}")
