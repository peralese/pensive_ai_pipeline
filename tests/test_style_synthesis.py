from __future__ import annotations

from pathlib import Path

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.pipeline import RetrievalSelection, generate_draft
from pensive_ai_pipeline.style.profile import StyleProfile
from pensive_ai_pipeline.style.scoring import score_voice_match
from pensive_ai_pipeline.style.synthesizer import AnchorDoc, default_style_profile, synthesize_style_profile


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
        retrieval_method="tfidf",
        embeddings_batch_size=16,
        embeddings_max_chars_per_doc=20000,
        auto_reindex_corpus=True,
        auto_reindex_mode="auto",
        auto_reindex_max_files=500,
        corpus_stale_check="hash",
        retrieval_log_level="summary",
        style_synthesis_enabled=True,
        style_polish="off",
        style_min_anchors=1,
        auto_rewrite_enabled=False,
    )


def _valid_markdown() -> str:
    return (
        "# Distinctive Title\n\n"
        "## TL;DR\n- Insight one\n- Insight two\n- Insight three\n\n"
        "## Body\nThis is the body.\n\n"
        "## Key Takeaways\n- A\n- B\n- C\n\n"
        "## Final Thoughts\nFinal paragraph.\n\n"
        "## Tags\nbooks,review,notes,reflection,writing\n\n"
        "## Authenticity Check\nNo assumptions made.\n"
    )


def test_style_profile_json_roundtrip() -> None:
    profile = default_style_profile(["Example1.txt", "Example2.txt"])
    restored = StyleProfile.from_json(profile.to_json())
    assert restored.source_anchors == ["Example1.txt", "Example2.txt"]
    assert restored.voice_rules
    assert restored.banned_generic_phrases
    assert restored.to_prompt_block().startswith("VOICE CONSTRAINTS:")


def test_voice_scoring_penalizes_generic_phrases() -> None:
    profile = default_style_profile(["Example1.txt"])
    draft = (
        "This is an engaging and immersive read and a must-read for everyone. "
        "It is very very good. I loved it."
    )
    result = score_voice_match(draft, profile)
    assert result["score"] < 100
    assert any("generic phrases" in reason for reason in result["reasons"])


def test_pipeline_injects_style_profile_into_prompt(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("Transcript content.", encoding="utf-8")

    custom_profile = default_style_profile(["anchor.md"])
    custom_profile.voice_rules = ["Use reflective framing.", "Use first-person observations."]

    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.select_style_anchors",
        lambda *_args, **_kwargs: RetrievalSelection(
            method="tfidf",
            anchors=[{"filename": "anchor.md", "excerpt": "Anchor excerpt"}],
            scores={"anchor.md": 0.9},
            ranked=[("anchor.md", 0.9)],
        ),
    )
    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline._load_anchor_docs",
        lambda *_args, **_kwargs: [AnchorDoc(filename="anchor.md", content="Sample anchor body.")],
    )
    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.synthesize_style_profile",
        lambda *args, **kwargs: custom_profile,
    )

    captured_messages: list[list[dict[str, str]]] = []

    def fake_chat(self, messages):  # type: ignore[no-untyped-def]
        captured_messages.append(messages)
        return _valid_markdown()

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", fake_chat)
    generate_draft(transcript, settings)

    assert captured_messages
    prompt_text = "\n".join(m["content"] for m in captured_messages[0])
    assert "VOICE CONSTRAINTS:" in prompt_text
    assert "Use reflective framing." in prompt_text


def test_style_polish_off_does_not_call_llm_twice(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.style_synthesis_enabled = False
    settings.style_polish = "off"
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("Transcript content.", encoding="utf-8")

    call_count = {"count": 0}

    def fake_chat(self, messages):  # type: ignore[no-untyped-def]
        call_count["count"] += 1
        return _valid_markdown()

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", fake_chat)
    generate_draft(transcript, settings)
    assert call_count["count"] == 1


def test_style_synthesizer_fallback_when_insufficient_anchors() -> None:
    class FakeLLM:
        def __init__(self) -> None:
            self.called = False

        def chat(self, messages):  # type: ignore[no-untyped-def]
            self.called = True
            return "{}"

    fake_llm = FakeLLM()
    anchors = [AnchorDoc(filename="one.md", content="Short content.")]
    profile = synthesize_style_profile(
        anchors=anchors,
        llm_client=fake_llm,
        messages_builder=lambda anchors, sentence_stats: [],  # noqa: ARG005
        min_anchors=2,
    )
    assert fake_llm.called is False
    assert profile.source_anchors == ["one.md"]
    assert profile.voice_rules
