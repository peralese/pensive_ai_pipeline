from pathlib import Path

import numpy as np

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.vectorstore.indexer import index_corpus
from pensive_ai_pipeline.vectorstore.store import SQLiteVectorStore


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0
        self.model = "fake-embedding-model"

    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        self.calls += len(texts)
        return [np.array([float(len(text))], dtype=np.float32) for text in texts]


def _settings(base: Path) -> Settings:
    return Settings(
        openai_api_key="key",
        openai_whisper_model="whisper-1",
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.1:8b",
        log_level="INFO",
        data_dir=base / "data",
        corpus_dir=base / "data" / "corpus_posts",
        corpus_top_k=3,
        corpus_max_docs=50,
        corpus_excerpt_chars=1000,
        draft_style="book_review",
        voice_tone="balanced",
        embeddings_provider="openai",
        openai_embedding_model="text-embedding-3-small",
        vectorstore_backend="sqlite",
        vectorstore_path=base / "data" / "vectorstore" / "pensive_vectors.sqlite",
        retrieval_method="embeddings",
        embeddings_batch_size=16,
        embeddings_max_chars_per_doc=20000,
        auto_reindex_corpus=True,
        auto_reindex_mode="auto",
        auto_reindex_max_files=500,
        corpus_stale_check="hash",
        retrieval_log_level="summary",
    )


def test_indexer_skips_unchanged_docs(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    (settings.corpus_dir / "a.md").write_text("alpha", encoding="utf-8")
    (settings.corpus_dir / "b.md").write_text("beta", encoding="utf-8")

    store = SQLiteVectorStore(settings.vectorstore_path)
    embedder = FakeEmbedder()

    first = index_corpus(settings=settings, force=False, store=store, embedder=embedder)
    assert first.total_docs == 2
    assert first.indexed == 2
    assert first.skipped_unchanged == 0

    second = index_corpus(settings=settings, force=False, store=store, embedder=embedder)
    assert second.total_docs == 2
    assert second.indexed == 0
    assert second.skipped_unchanged == 2
