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
    monkeypatch.delenv("EMBEDDINGS_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("VECTORSTORE_BACKEND", raising=False)
    monkeypatch.delenv("VECTORSTORE_PATH", raising=False)
    monkeypatch.delenv("RETRIEVAL_METHOD", raising=False)
    monkeypatch.delenv("EMBEDDINGS_BATCH_SIZE", raising=False)
    monkeypatch.delenv("EMBEDDINGS_MAX_CHARS_PER_DOC", raising=False)
    monkeypatch.delenv("AUTO_REINDEX_CORPUS", raising=False)
    monkeypatch.delenv("AUTO_REINDEX_MODE", raising=False)
    monkeypatch.delenv("AUTO_REINDEX_MAX_FILES", raising=False)
    monkeypatch.delenv("CORPUS_STALE_CHECK", raising=False)
    monkeypatch.delenv("RETRIEVAL_LOG_LEVEL", raising=False)
    monkeypatch.delenv("STYLE_SYNTHESIS_ENABLED", raising=False)
    monkeypatch.delenv("STYLE_PROFILE_CACHE", raising=False)
    monkeypatch.delenv("STYLE_POLISH", raising=False)
    monkeypatch.delenv("STYLE_TOP_K_ANCHORS", raising=False)
    monkeypatch.delenv("STYLE_MIN_ANCHORS", raising=False)
    monkeypatch.delenv("STYLE_PROFILE_MODEL", raising=False)
    monkeypatch.delenv("AUTO_REWRITE_ENABLED", raising=False)
    monkeypatch.delenv("AUTO_REWRITE_MAX_PASSES", raising=False)
    monkeypatch.delenv("AUTO_REWRITE_STALL_PASSES", raising=False)
    monkeypatch.delenv("AUTO_REWRITE_MIN_ISSUE_REDUCTION", raising=False)
    monkeypatch.delenv("AUTO_REWRITE_MIN_VOICE_IMPROVEMENT", raising=False)
    monkeypatch.delenv("AUTO_REWRITE_MODEL", raising=False)
    monkeypatch.delenv("PUBLISH_TARGET", raising=False)
    monkeypatch.delenv("BLOGGER_BLOG_ID", raising=False)
    monkeypatch.delenv("BLOGGER_CLIENT_SECRETS", raising=False)
    monkeypatch.delenv("BLOGGER_TOKEN_PATH", raising=False)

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
    assert settings.embeddings_provider == "openai"
    assert settings.openai_embedding_model == "text-embedding-3-small"
    assert settings.vectorstore_backend == "sqlite"
    assert str(settings.vectorstore_path) == "data/vectorstore/pensive_vectors.sqlite"
    assert settings.retrieval_method == "embeddings"
    assert settings.embeddings_batch_size == 16
    assert settings.embeddings_max_chars_per_doc == 20000
    assert settings.auto_reindex_corpus is True
    assert settings.auto_reindex_mode == "auto"
    assert settings.auto_reindex_max_files == 500
    assert settings.corpus_stale_check == "hash"
    assert settings.retrieval_log_level == "summary"
    assert settings.style_synthesis_enabled is True
    assert settings.style_profile_cache == "per_run"
    assert settings.style_polish == "light"
    assert settings.style_top_k_anchors == 3
    assert settings.style_min_anchors == 2
    assert settings.style_profile_model == ""
    assert settings.auto_rewrite_enabled is True
    assert settings.auto_rewrite_max_passes == 5
    assert settings.auto_rewrite_stall_passes == 2
    assert settings.auto_rewrite_min_issue_reduction == 1
    assert settings.auto_rewrite_min_voice_improvement == 0.0
    assert settings.auto_rewrite_model == ""
    assert settings.publish_target == "file"
    assert settings.blogger_blog_id == ""
    assert settings.blogger_client_secrets == ""
    assert str(settings.blogger_token_path) == "data/blogger/token.json"
