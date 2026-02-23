from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - allows import before deps install
    def load_dotenv() -> bool:
        return False


load_dotenv()


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


@dataclass(slots=True)
class Settings:
    openai_api_key: str
    openai_whisper_model: str
    ollama_base_url: str
    ollama_model: str
    log_level: str
    data_dir: Path
    corpus_dir: Path
    corpus_top_k: int
    corpus_max_docs: int
    corpus_excerpt_chars: int
    draft_style: str
    voice_tone: str
    embeddings_provider: str
    openai_embedding_model: str
    vectorstore_backend: str
    vectorstore_path: Path
    retrieval_method: str
    embeddings_batch_size: int
    embeddings_max_chars_per_doc: int
    auto_reindex_corpus: bool
    auto_reindex_mode: str
    auto_reindex_max_files: int
    corpus_stale_check: str
    retrieval_log_level: str
    style_synthesis_enabled: bool = True
    style_profile_cache: str = "per_run"
    style_polish: str = "light"
    style_top_k_anchors: int = 3
    style_min_anchors: int = 2
    style_profile_model: str = ""
    auto_rewrite_enabled: bool = True
    auto_rewrite_max_passes: int = 5
    auto_rewrite_stall_passes: int = 2
    auto_rewrite_min_issue_reduction: int = 1
    auto_rewrite_min_voice_improvement: float = 0.0
    auto_rewrite_model: str = ""
    publish_target: str = "file"
    blogger_blog_id: str = ""
    blogger_client_secrets: str = ""
    blogger_token_path: Path = Path("data/blogger/token.json")


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_whisper_model=os.getenv("OPENAI_WHISPER_MODEL", "whisper-1"),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        data_dir=data_dir,
        corpus_dir=Path(os.getenv("CORPUS_DIR", "data/corpus_posts")),
        corpus_top_k=int(os.getenv("CORPUS_TOP_K", "3")),
        corpus_max_docs=int(os.getenv("CORPUS_MAX_DOCS", "50")),
        corpus_excerpt_chars=int(os.getenv("CORPUS_EXCERPT_CHARS", "1000")),
        draft_style=os.getenv("DRAFT_STYLE", "book_review"),
        voice_tone=os.getenv("VOICE_TONE", "balanced"),
        embeddings_provider=os.getenv("EMBEDDINGS_PROVIDER", "openai"),
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        vectorstore_backend=os.getenv("VECTORSTORE_BACKEND", "sqlite"),
        vectorstore_path=Path(os.getenv("VECTORSTORE_PATH", "data/vectorstore/pensive_vectors.sqlite")),
        retrieval_method=os.getenv("RETRIEVAL_METHOD", "embeddings"),
        embeddings_batch_size=int(os.getenv("EMBEDDINGS_BATCH_SIZE", "16")),
        embeddings_max_chars_per_doc=int(os.getenv("EMBEDDINGS_MAX_CHARS_PER_DOC", "20000")),
        auto_reindex_corpus=os.getenv("AUTO_REINDEX_CORPUS", "true").lower() in {"1", "true", "yes", "on"},
        auto_reindex_mode=os.getenv("AUTO_REINDEX_MODE", "auto"),
        auto_reindex_max_files=int(os.getenv("AUTO_REINDEX_MAX_FILES", "500")),
        corpus_stale_check=os.getenv("CORPUS_STALE_CHECK", "hash"),
        retrieval_log_level=os.getenv("RETRIEVAL_LOG_LEVEL", "summary"),
        style_synthesis_enabled=os.getenv("STYLE_SYNTHESIS_ENABLED", "true").lower() in {"1", "true", "yes", "on"},
        style_profile_cache=os.getenv("STYLE_PROFILE_CACHE", "per_run"),
        style_polish=os.getenv("STYLE_POLISH", "light"),
        style_top_k_anchors=int(os.getenv("STYLE_TOP_K_ANCHORS", "3")),
        style_min_anchors=int(os.getenv("STYLE_MIN_ANCHORS", "2")),
        style_profile_model=os.getenv("STYLE_PROFILE_MODEL", ""),
        auto_rewrite_enabled=os.getenv("AUTO_REWRITE_ENABLED", "true").lower() in {"1", "true", "yes", "on"},
        auto_rewrite_max_passes=int(os.getenv("AUTO_REWRITE_MAX_PASSES", "5")),
        auto_rewrite_stall_passes=int(os.getenv("AUTO_REWRITE_STALL_PASSES", "2")),
        auto_rewrite_min_issue_reduction=int(os.getenv("AUTO_REWRITE_MIN_ISSUE_REDUCTION", "1")),
        auto_rewrite_min_voice_improvement=float(os.getenv("AUTO_REWRITE_MIN_VOICE_IMPROVEMENT", "0.0")),
        auto_rewrite_model=os.getenv("AUTO_REWRITE_MODEL", ""),
        publish_target=os.getenv("PUBLISH_TARGET", "file"),
        blogger_blog_id=os.getenv("BLOGGER_BLOG_ID", ""),
        blogger_client_secrets=os.getenv("BLOGGER_CLIENT_SECRETS", ""),
        blogger_token_path=Path(os.getenv("BLOGGER_TOKEN_PATH", "data/blogger/token.json")),
    )


def validate_for_transcription(settings: Settings) -> None:
    if not settings.openai_api_key:
        raise ConfigError(
            "OPENAI_API_KEY is required for transcription. "
            "Set it in your environment or .env file."
        )


def validate_for_drafting(settings: Settings) -> None:
    if not settings.ollama_base_url:
        raise ConfigError("OLLAMA_BASE_URL is required.")
    if not settings.ollama_model:
        raise ConfigError("OLLAMA_MODEL is required.")
    if settings.corpus_top_k < 1:
        raise ConfigError("CORPUS_TOP_K must be >= 1.")
    if settings.corpus_max_docs < 1:
        raise ConfigError("CORPUS_MAX_DOCS must be >= 1.")
    if settings.corpus_excerpt_chars < 200:
        raise ConfigError("CORPUS_EXCERPT_CHARS must be >= 200.")
    if settings.draft_style != "book_review":
        raise ConfigError("DRAFT_STYLE must be 'book_review' for now.")
    if settings.voice_tone not in {"strict", "balanced", "loose"}:
        raise ConfigError("VOICE_TONE must be one of: strict, balanced, loose.")
    if settings.embeddings_provider != "openai":
        raise ConfigError("EMBEDDINGS_PROVIDER must be 'openai' for now.")
    if settings.vectorstore_backend != "sqlite":
        raise ConfigError("VECTORSTORE_BACKEND must be 'sqlite' for now.")
    if settings.retrieval_method not in {"embeddings", "tfidf"}:
        raise ConfigError("RETRIEVAL_METHOD must be one of: embeddings, tfidf.")
    if settings.embeddings_batch_size < 1:
        raise ConfigError("EMBEDDINGS_BATCH_SIZE must be >= 1.")
    if settings.embeddings_max_chars_per_doc < 1000:
        raise ConfigError("EMBEDDINGS_MAX_CHARS_PER_DOC must be >= 1000.")
    if settings.auto_reindex_mode not in {"auto", "warn", "error"}:
        raise ConfigError("AUTO_REINDEX_MODE must be one of: auto, warn, error.")
    if settings.auto_reindex_max_files < 1:
        raise ConfigError("AUTO_REINDEX_MAX_FILES must be >= 1.")
    if settings.corpus_stale_check not in {"hash", "mtime"}:
        raise ConfigError("CORPUS_STALE_CHECK must be one of: hash, mtime.")
    if settings.retrieval_log_level not in {"off", "summary", "debug"}:
        raise ConfigError("RETRIEVAL_LOG_LEVEL must be one of: off, summary, debug.")
    if settings.style_profile_cache not in {"per_run", "per_anchor_set"}:
        raise ConfigError("STYLE_PROFILE_CACHE must be one of: per_run, per_anchor_set.")
    if settings.style_polish not in {"off", "light", "strict"}:
        raise ConfigError("STYLE_POLISH must be one of: off, light, strict.")
    if settings.style_top_k_anchors < 1:
        raise ConfigError("STYLE_TOP_K_ANCHORS must be >= 1.")
    if settings.style_min_anchors < 1:
        raise ConfigError("STYLE_MIN_ANCHORS must be >= 1.")
    if settings.auto_rewrite_max_passes < 1:
        raise ConfigError("AUTO_REWRITE_MAX_PASSES must be >= 1.")
    if settings.auto_rewrite_stall_passes < 1:
        raise ConfigError("AUTO_REWRITE_STALL_PASSES must be >= 1.")
    if settings.auto_rewrite_min_issue_reduction < 1:
        raise ConfigError("AUTO_REWRITE_MIN_ISSUE_REDUCTION must be >= 1.")
    if settings.auto_rewrite_min_voice_improvement < 0:
        raise ConfigError("AUTO_REWRITE_MIN_VOICE_IMPROVEMENT must be >= 0.")
    if settings.publish_target not in {"file", "blogger"}:
        raise ConfigError("PUBLISH_TARGET must be one of: file, blogger.")
