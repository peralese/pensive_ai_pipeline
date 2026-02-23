from __future__ import annotations

from typing import Iterable

import numpy as np

try:
    from openai import OpenAI
except ModuleNotFoundError:  # pragma: no cover - import guard for pre-install help usage
    OpenAI = None  # type: ignore[assignment]


class EmbeddingsError(RuntimeError):
    """Raised when embedding generation fails."""


class OpenAIEmbeddingsClient:
    def __init__(self, api_key: str, model: str, batch_size: int = 16, max_chars_per_doc: int = 20000) -> None:
        if OpenAI is None:
            raise EmbeddingsError("openai package is not installed. Run: pip install -r requirements.txt")
        if not api_key:
            raise EmbeddingsError(
                "OPENAI_API_KEY is required for embeddings. Set it in your environment or .env file."
            )
        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._batch_size = max(1, batch_size)
        self._max_chars = max(1000, max_chars_per_doc)

    @property
    def model(self) -> str:
        return self._model

    def _chunks(self, items: list[str]) -> Iterable[list[str]]:
        for i in range(0, len(items), self._batch_size):
            yield items[i : i + self._batch_size]

    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        truncated = [text[: self._max_chars] for text in texts]
        vectors: list[np.ndarray] = []
        for chunk in self._chunks(truncated):
            try:
                response = self._client.embeddings.create(
                    model=self._model,
                    input=chunk,
                )
            except Exception as exc:  # pragma: no cover - network/service failures
                raise EmbeddingsError(f"OpenAI embeddings request failed: {exc}") from exc
            for item in response.data:
                vectors.append(np.asarray(item.embedding, dtype=np.float32))
        return vectors

