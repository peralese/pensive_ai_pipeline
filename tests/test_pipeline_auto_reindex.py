from pathlib import Path

import pytest

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.pipeline import _select_style_anchors_embeddings
from pensive_ai_pipeline.vectorstore.indexer import CorpusDiff, IndexStats
from pensive_ai_pipeline.vectorstore.retrieval import RetrievedDoc


def _settings(base: Path, mode: str) -> Settings:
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
        auto_reindex_mode=mode,
        auto_reindex_max_files=500,
        corpus_stale_check="hash",
        retrieval_log_level="summary",
    )


class FakeStore:
    def __init__(self, count_value: int = 1) -> None:
        self._count_value = count_value

    def count(self) -> int:
        return self._count_value


class FakeEmbedder:
    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        pass


def test_pipeline_auto_mode_triggers_index_once(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path, mode="auto")
    anchor_file = tmp_path / "a.md"
    anchor_file.write_text("anchor content", encoding="utf-8")
    calls = {"index": 0}

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.SQLiteVectorStore", lambda path: FakeStore(1))
    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.is_index_stale",
        lambda store, s: (True, CorpusDiff(added=["a.md"], removed=[], modified=[], unchanged_count=0)),
    )

    def fake_index_corpus(settings, force=False, store=None):  # type: ignore[no-untyped-def]
        calls["index"] += 1
        return IndexStats(total_docs=1, indexed=1, skipped_unchanged=0, removed=0)

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.index_corpus", fake_index_corpus)
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OpenAIEmbeddingsClient", FakeEmbedder)
    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.retrieve_top_k",
        lambda query_text, k, embedder, store: [RetrievedDoc(filename="a.md", score=0.9, path=str(anchor_file))],
    )

    selection = _select_style_anchors_embeddings("query", settings)
    assert calls["index"] == 1
    assert selection.anchors[0]["filename"] == "a.md"
    assert selection.method == "embeddings"


def test_warn_mode_does_not_reindex(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path, mode="warn")
    anchor_file = tmp_path / "a.md"
    anchor_file.write_text("anchor content", encoding="utf-8")
    calls = {"index": 0}

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.SQLiteVectorStore", lambda path: FakeStore(1))
    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.is_index_stale",
        lambda store, s: (True, CorpusDiff(added=["a.md"], removed=[], modified=[], unchanged_count=0)),
    )

    def fake_index_corpus(settings, force=False, store=None):  # type: ignore[no-untyped-def]
        calls["index"] += 1
        return IndexStats(total_docs=1, indexed=1, skipped_unchanged=0, removed=0)

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.index_corpus", fake_index_corpus)
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OpenAIEmbeddingsClient", FakeEmbedder)
    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.retrieve_top_k",
        lambda query_text, k, embedder, store: [RetrievedDoc(filename="a.md", score=0.9, path=str(anchor_file))],
    )

    selection = _select_style_anchors_embeddings("query", settings)
    assert calls["index"] == 0
    assert selection.method == "embeddings"


def test_error_mode_raises(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path, mode="error")
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.SQLiteVectorStore", lambda path: FakeStore(1))
    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.is_index_stale",
        lambda store, s: (True, CorpusDiff(added=["a.md"], removed=[], modified=[], unchanged_count=0)),
    )

    with pytest.raises(RuntimeError) as exc_info:
        _select_style_anchors_embeddings("query", settings)
    assert "Corpus changed" in str(exc_info.value)
