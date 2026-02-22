from pensive_ai_pipeline.config import load_settings


def test_load_settings_defaults(monkeypatch) -> None:
    load_settings.cache_clear()
    monkeypatch.delenv("OPENAI_WHISPER_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("CORPUS_DIR", raising=False)
    monkeypatch.delenv("CORPUS_TOP_K", raising=False)
    monkeypatch.delenv("CORPUS_MAX_DOCS", raising=False)
    monkeypatch.delenv("CORPUS_EXCERPT_CHARS", raising=False)
    monkeypatch.delenv("DRAFT_STYLE", raising=False)
    monkeypatch.delenv("VOICE_TONE", raising=False)

    settings = load_settings()
    assert settings.openai_whisper_model == "whisper-1"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_model == "llama3.1:8b"
    assert str(settings.corpus_dir) == "data/corpus_posts"
    assert settings.corpus_top_k == 3
    assert settings.corpus_max_docs == 50
    assert settings.corpus_excerpt_chars == 1000
    assert settings.draft_style == "book_review"
    assert settings.voice_tone == "balanced"
