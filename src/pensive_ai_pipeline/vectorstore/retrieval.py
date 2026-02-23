from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from pensive_ai_pipeline.vectorstore.embeddings import OpenAIEmbeddingsClient
from pensive_ai_pipeline.vectorstore.store import SQLiteVectorStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RetrievedDoc:
    filename: str
    score: float
    path: str


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def retrieve_top_k(
    query_text: str,
    k: int,
    embedder: OpenAIEmbeddingsClient,
    store: SQLiteVectorStore,
) -> list[RetrievedDoc]:
    docs = store.list_documents()
    if not docs:
        logger.warning("No embeddings index found or store is empty. Run index-corpus first.")
        return []

    query_embeddings = embedder.embed_texts([query_text])
    if not query_embeddings:
        return []
    query_vec = query_embeddings[0]

    scored: list[RetrievedDoc] = []
    for doc in docs:
        score = _cosine_similarity(query_vec, doc.embedding)
        scored.append(RetrievedDoc(filename=doc.filename, score=score, path=doc.path))
    scored.sort(key=lambda item: (-item.score, item.filename))
    return scored[: max(1, k)]

