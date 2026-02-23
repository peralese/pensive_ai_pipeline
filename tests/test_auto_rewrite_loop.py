from __future__ import annotations

import logging
from pathlib import Path

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.pipeline import generate_draft
from pensive_ai_pipeline.style.evaluation import EvaluationIssues, StyleEvaluation, evaluate_draft
from pensive_ai_pipeline.style.profile import StyleProfile
from pensive_ai_pipeline.style.rewrite import rewrite_sections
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
        retrieval_method="tfidf",
        embeddings_batch_size=16,
        embeddings_max_chars_per_doc=20000,
        auto_reindex_corpus=True,
        auto_reindex_mode="auto",
        auto_reindex_max_files=500,
        corpus_stale_check="hash",
        retrieval_log_level="summary",
        style_synthesis_enabled=False,
        style_polish="off",
        auto_rewrite_enabled=True,
        auto_rewrite_max_passes=3,
        auto_rewrite_stall_passes=2,
        auto_rewrite_min_issue_reduction=1,
        auto_rewrite_min_voice_improvement=0.0,
    )


def _profile() -> StyleProfile:
    return StyleProfile(
        version="1.0",
        source_anchors=[],
        extracted_at="2026-01-01T00:00:00+00:00",
        voice_rules=["Use first-person voice."],
        avoid_rules=["Avoid generic praise."],
        structure_patterns=["Use clear sections."],
        tone_markers=["reflective"],
        sentence_rhythm={"avg_sentence_len": 14.0, "sentence_len_min": 6, "sentence_len_max": 24},
        vocabulary_notes=["Prefer specific wording."],
        evidence_habits=["Add one balanced counterpoint."],
        banned_generic_phrases=["well-written", "highly recommend"],
        signature_moves=["balanced counterpoint"],
    )


def _draft_with_generic() -> str:
    return (
        "# Title\n\n"
        "## TL;DR\n- Point one\n- Point two\n- Point three\n\n"
        "## Body\nThis book is well-written and I highly recommend it.\n\n"
        "## Key Takeaways\n- Good pacing\n- Strong setting\n- Great ending\n\n"
        "## Final Thoughts\nI highly recommend it.\n\n"
        "## Tags\nwarhammer,review,books,scifi,audio\n\n"
        "## Authenticity Check\nNo assumptions made.\n"
    )


def _eval(voice: int, generic: int, section: int, style: int) -> StyleEvaluation:
    return StyleEvaluation(
        voice_match_score=voice,
        issues=EvaluationIssues(
            generic_phrases=["g"] * generic,
            section_warnings=["s"] * section,
            style_warnings=["w"] * style,
            total_issue_count=generic + section + style,
        ),
        reasons=[],
        missing_balanced_counterpoint=False,
        marketing_tone=False,
        repetitive_openings=False,
        superlative_count=0,
    )


def test_evaluation_detects_generic_phrase_reason() -> None:
    evaluation = evaluate_draft(_draft_with_generic(), _profile(), transcript_text="Transcript text.")
    assert "well-written" in evaluation.issues.generic_phrases
    assert "highly recommend" in evaluation.issues.generic_phrases
    assert any("generic phrases" in reason for reason in evaluation.reasons)


def test_rewrite_sections_reduces_generic_phrases() -> None:
    evaluation = evaluate_draft(_draft_with_generic(), _profile(), transcript_text="Transcript text.")
    rewritten = rewrite_sections(
        draft_md=_draft_with_generic(),
        transcript="Transcript text.",
        profile=_profile(),
        evaluation=evaluation,
        llm_client=None,
    )
    reevaluation = evaluate_draft(rewritten.markdown, _profile(), transcript_text="Transcript text.")
    assert len(reevaluation.issues.generic_phrases) == 0


def test_stops_early_when_issues_resolved(monkeypatch, tmp_path: Path, caplog) -> None:
    settings = _settings(tmp_path)
    transcript_path = tmp_path / "transcript.txt"
    transcript_path.write_text("Transcript text.", encoding="utf-8")
    caplog.set_level(logging.INFO)

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", lambda self, messages: _draft_with_generic())

    evaluations = [_eval(80, 2, 1, 1), _eval(88, 1, 0, 1), _eval(92, 0, 0, 0)]

    def fake_eval(markdown, profile, transcript_text=None):  # type: ignore[no-untyped-def]
        return evaluations.pop(0)

    def fake_rewrite(draft_md, transcript, profile, evaluation, llm_client=None, selected_anchor_filenames=None):  # type: ignore[no-untyped-def]
        from pensive_ai_pipeline.style.rewrite import RewriteResult

        return RewriteResult(markdown=draft_md.replace("well-written", "specific"), rewritten_sections=["Body"], notes=[])

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.evaluate_draft", fake_eval)
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.rewrite_sections", fake_rewrite)
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.score_voice_match", lambda *args, **kwargs: {"score": 92, "reasons": []})

    draft_path = generate_draft(transcript_path, settings)
    manifest = read_json(draft_path.with_suffix(".json"))
    assert len(manifest["rewrite_pass_files"]) == 3  # p0 + p1 + p2
    assert "rewrite | accepted pass=2" in caplog.text


def test_stops_on_stall_after_configured_window(monkeypatch, tmp_path: Path, caplog) -> None:
    settings = _settings(tmp_path)
    settings.auto_rewrite_max_passes = 5
    settings.auto_rewrite_stall_passes = 2
    transcript_path = tmp_path / "transcript.txt"
    transcript_path.write_text("Transcript text.", encoding="utf-8")
    caplog.set_level(logging.INFO)

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", lambda self, messages: _draft_with_generic())
    evaluations = [_eval(80, 2, 1, 1), _eval(80, 2, 1, 1), _eval(80, 2, 1, 1)]
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.evaluate_draft", lambda *args, **kwargs: evaluations.pop(0) if evaluations else _eval(80, 2, 1, 1))
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.score_voice_match", lambda *args, **kwargs: {"score": 80, "reasons": []})
    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.rewrite_sections",
        lambda draft_md, transcript, profile, evaluation, llm_client=None, selected_anchor_filenames=None: __import__(
            "pensive_ai_pipeline.style.rewrite", fromlist=["RewriteResult"]
        ).RewriteResult(markdown=draft_md, rewritten_sections=["Body"], notes=[]),
    )

    generate_draft(transcript_path, settings)
    assert "rewrite | stopped (stall) pass=2" in caplog.text


def test_respects_max_passes_and_writes_pass_files(monkeypatch, tmp_path: Path, caplog) -> None:
    settings = _settings(tmp_path)
    settings.auto_rewrite_max_passes = 2
    settings.auto_rewrite_stall_passes = 10
    transcript_path = tmp_path / "transcript.txt"
    transcript_path.write_text("Transcript text.", encoding="utf-8")
    caplog.set_level(logging.INFO)

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", lambda self, messages: _draft_with_generic())
    evaluations = [_eval(70, 2, 1, 1), _eval(69, 2, 1, 1), _eval(68, 2, 1, 1)]
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.evaluate_draft", lambda *args, **kwargs: evaluations.pop(0) if evaluations else _eval(68, 2, 1, 1))
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.score_voice_match", lambda *args, **kwargs: {"score": 68, "reasons": []})
    monkeypatch.setattr(
        "pensive_ai_pipeline.pipeline.rewrite_sections",
        lambda draft_md, transcript, profile, evaluation, llm_client=None, selected_anchor_filenames=None: __import__(
            "pensive_ai_pipeline.style.rewrite", fromlist=["RewriteResult"]
        ).RewriteResult(markdown=draft_md, rewritten_sections=["Body"], notes=[]),
    )

    draft_path = generate_draft(transcript_path, settings)
    manifest = read_json(draft_path.with_suffix(".json"))
    files = [Path(path) for path in manifest["rewrite_pass_files"]]
    assert len(files) == 3  # p0, p1, p2
    assert all(path.exists() for path in files)
    assert "rewrite | stopped (max_passes) pass=2" in caplog.text


def test_final_selected_draft_is_best_not_last(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.auto_rewrite_max_passes = 3
    settings.auto_rewrite_stall_passes = 10
    transcript_path = tmp_path / "transcript.txt"
    transcript_path.write_text("Transcript text.", encoding="utf-8")
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.OllamaClient.chat", lambda self, messages: _draft_with_generic())

    evaluations = [
        _eval(70, 3, 0, 0),  # initial
        _eval(90, 1, 0, 0),  # best on pass 1
        _eval(85, 2, 0, 0),  # worse pass 2
        _eval(84, 2, 0, 0),  # worse pass 3
    ]

    def fake_eval(markdown, profile, transcript_text=None):  # type: ignore[no-untyped-def]
        return evaluations.pop(0)

    versions = ["PASS1", "PASS2", "PASS3"]

    def fake_rewrite(draft_md, transcript, profile, evaluation, llm_client=None, selected_anchor_filenames=None):  # type: ignore[no-untyped-def]
        from pensive_ai_pipeline.style.rewrite import RewriteResult

        marker = versions.pop(0)
        return RewriteResult(markdown=draft_md + f"\n\n{marker}\n", rewritten_sections=["Body"], notes=[])

    monkeypatch.setattr("pensive_ai_pipeline.pipeline.evaluate_draft", fake_eval)
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.rewrite_sections", fake_rewrite)
    monkeypatch.setattr("pensive_ai_pipeline.pipeline.score_voice_match", lambda *args, **kwargs: {"score": 90, "reasons": []})

    draft_path = generate_draft(transcript_path, settings)
    final_markdown = draft_path.read_text(encoding="utf-8")
    assert "PASS1" in final_markdown
    assert "PASS2" not in final_markdown
    assert "PASS3" not in final_markdown
