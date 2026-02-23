from pathlib import Path

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.pipeline import RetrievalSelection, generate_draft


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


def _valid_markdown() -> str:
    return (
        "# Title\n\n"
        "## TL;DR\n- One\n- Two\n- Three\n\n"
        "## Body\nBody paragraph.\n\n"
        "## Key Takeaways\n- A\n- B\n- C\n\n"
        "## Final Thoughts\nFinal note.\n\n"
        "## Tags\nbook,review,notes,reflection,writing\n\n"
        "## Authenticity Check\nNo assumptions made.\n"
    )


def test_embeddings_retrieval_logs_method_and_scores(monkeypatch, tmp_path: Path, caplog) -> None:
    settings = _settings(tmp_path)
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("Transcript content", encoding="utf-8")

    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.select_style_anchors",
        lambda text, s: RetrievalSelection(
            method="embeddings",
            anchors=[{"filename": "Example2.txt", "excerpt": "x"}],
            scores={"Example2.txt": 0.872},
            ranked=[("Example2.txt", 0.872), ("Example4.txt", 0.821), ("Example1.txt", 0.781)],
            reason=None,
        ),
    )
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", lambda self, messages: _valid_markdown())

    caplog.set_level("INFO")
    generate_draft(transcript, settings)
    text = caplog.text
    assert "retrieval | method=embeddings top_k=3 selected=1" in text
    assert "retrieval | matches: Example2.txt(0.872), Example4.txt(0.821), Example1.txt(0.781)" in text


def test_empty_index_logs_selected_zero_and_warning(monkeypatch, tmp_path: Path, caplog) -> None:
    settings = _settings(tmp_path)
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("Transcript content", encoding="utf-8")

    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.select_style_anchors",
        lambda text, s: RetrievalSelection(
            method="tfidf",
            anchors=[],
            scores={},
            ranked=[],
            reason="index_missing",
        ),
    )
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", lambda self, messages: _valid_markdown())

    caplog.set_level("INFO")
    generate_draft(transcript, settings)
    text = caplog.text
    assert "retrieval | method=tfidf top_k=0 selected=0" in text
    assert "retrieval | fallback=tfidf reason=index_missing" in text


def test_fallback_to_tfidf_logs_reason(monkeypatch, tmp_path: Path, caplog) -> None:
    settings = _settings(tmp_path)
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("Transcript content", encoding="utf-8")

    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.select_style_anchors",
        lambda text, s: RetrievalSelection(
            method="tfidf",
            anchors=[{"filename": "Example1.txt", "excerpt": "x"}],
            scores={"Example1.txt": 0.41},
            ranked=[("Example1.txt", 0.41)],
            reason="embeddings_error",
        ),
    )
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", lambda self, messages: _valid_markdown())

    caplog.set_level("INFO")
    generate_draft(transcript, settings)
    assert "retrieval | fallback=tfidf reason=embeddings_error" in caplog.text
