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
