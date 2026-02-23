from pathlib import Path

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.pipeline import build_draft_paths, build_transcript_paths


def _settings(base: Path) -> Settings:
    return Settings(
        openai_api_key="key",
        openai_whisper_model="whisper-1",
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.1:8b",
        log_level="INFO",
        data_dir=base,
        corpus_dir=base / "corpus_posts",
        corpus_top_k=3,
        corpus_max_docs=50,
        corpus_excerpt_chars=1000,
        draft_style="book_review",
        voice_tone="balanced",
        embeddings_provider="openai",
        openai_embedding_model="text-embedding-3-small",
        vectorstore_backend="sqlite",
        vectorstore_path=base / "vectorstore.sqlite",
        retrieval_method="embeddings",
        embeddings_batch_size=16,
        embeddings_max_chars_per_doc=20000,
        auto_reindex_corpus=True,
        auto_reindex_mode="auto",
        auto_reindex_max_files=500,
        corpus_stale_check="hash",
        retrieval_log_level="summary",
    )


def test_transcript_paths_created_under_data_dir(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    json_path, txt_path = build_transcript_paths(Path("input.wav"), "abc123", settings)
    assert json_path == tmp_path / "transcripts" / "input_abc123.json"
    assert txt_path == tmp_path / "transcripts" / "input_abc123.txt"


def test_draft_paths_created_under_data_dir(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    md_path, json_path = build_draft_paths("t1", "d1", settings)
    assert md_path == tmp_path / "drafts" / "draft_t1_d1.md"
    assert json_path == tmp_path / "drafts" / "draft_t1_d1.json"
