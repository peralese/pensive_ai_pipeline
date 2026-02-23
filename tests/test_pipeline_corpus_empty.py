import json
from pathlib import Path

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.pipeline import generate_draft
from pensive_ai_pipeline.utils.files import read_json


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
        auto_reindex_corpus=False,
        auto_reindex_mode="warn",
        auto_reindex_max_files=500,
        corpus_stale_check="hash",
        retrieval_log_level="summary",
        style_polish="off",
        auto_rewrite_enabled=False,
    )


def test_generate_draft_with_empty_corpus(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    transcript_path = tmp_path / "transcript.txt"
    transcript_path.write_text("This is a reflective transcript about a book.", encoding="utf-8")

    def fake_chat(self, messages):  # type: ignore[no-untyped-def]
        assert "No style anchors were available." in messages[1]["content"]
        return json.dumps(
            {
                "title_options": ["A Better Title", "Another", "Third"],
                "chosen_title": "A Better Title",
                "tldr": ["One", "Two", "Three"],
                "tags": ["books", "review", "reflection", "notes", "reading"],
                "body_markdown": "## Intro\nText\n\n## Summary\nText\n\n## What Worked\nText\n\n## What Didn't\nText\n\n## Final Take\nText",
                "authenticity_check": "Assumed one missing detail.",
            }
        )

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", fake_chat)
    draft_md = generate_draft(transcript_path, settings)

    assert draft_md.exists()
    metadata = read_json(draft_md.with_suffix(".json"))
    assert metadata["style_anchors"] == []
    assert metadata["similarity_scores"] == {}


def test_generate_draft_with_empty_embeddings_index(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.corpus_dir.mkdir(parents=True, exist_ok=True)
    (settings.corpus_dir / "seed.md").write_text("Some prior style content.", encoding="utf-8")
    transcript_path = tmp_path / "transcript.txt"
    transcript_path.write_text("Transcript text with opinions.", encoding="utf-8")

    def fake_chat(self, messages):  # type: ignore[no-untyped-def]
        assert "Style anchors:" in messages[1]["content"]
        return "# Title\n\n## TL;DR\n- One insight\n- Two insight\n- Three insight\n\n## Body\nBody.\n\n## Key Takeaways\n- A\n- B\n- C\n\n## Final Thoughts\nClose.\n\n## Tags\nbooks,review,notes,reflection,writing\n\n## Authenticity Check\nNo assumptions made.\n"

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", fake_chat)
    draft_md = generate_draft(transcript_path, settings)
    metadata = read_json(draft_md.with_suffix(".json"))
    assert metadata["retrieval_method"] == "tfidf"
    assert metadata["style_anchors"] == ["seed.md"]
