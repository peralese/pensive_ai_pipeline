from pathlib import Path

import numpy as np

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.vectorstore.indexer import is_index_stale
from pensive_ai_pipeline.vectorstore.store import SQLiteVectorStore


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


def test_stale_detection_added_file(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    (settings.corpus_dir / "a.md").write_text("alpha", encoding="utf-8")

    store = SQLiteVectorStore(settings.vectorstore_path)
    stale, diff = is_index_stale(store, settings)
    assert stale is True
    assert diff.added == ["a.md"]


def test_stale_detection_modified_file(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    file_path = settings.corpus_dir / "a.md"
    file_path.write_text("alpha", encoding="utf-8")

    store = SQLiteVectorStore(settings.vectorstore_path)
    store.upsert_document("a.md", str(file_path), "oldhash", file_path.stat().st_mtime, np.array([1.0], dtype=np.float32))
    stale, diff = is_index_stale(store, settings)
    assert stale is True
    assert diff.modified == ["a.md"]


def test_stale_detection_removed_file(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    missing_path = settings.corpus_dir / "a.md"

    store = SQLiteVectorStore(settings.vectorstore_path)
    store.upsert_document("a.md", str(missing_path), "hash", 1.0, np.array([1.0], dtype=np.float32))
    stale, diff = is_index_stale(store, settings)
    assert stale is True
    assert diff.removed == ["a.md"]
