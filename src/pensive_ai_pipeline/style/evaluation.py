from __future__ import annotations

import re
from dataclasses import dataclass

from pensive_ai_pipeline.style.profile import StyleProfile
from pensive_ai_pipeline.utils.text import detect_generic_phrases, ensure_required_sections


@dataclass(slots=True)
class EvaluationIssues:
    generic_phrases: list[str]
    section_warnings: list[str]
    style_warnings: list[str]
    total_issue_count: int


@dataclass(slots=True)
class StyleEvaluation:
    voice_match_score: int
    issues: EvaluationIssues
    reasons: list[str]
    missing_balanced_counterpoint: bool
    marketing_tone: bool
    repetitive_openings: bool
    superlative_count: int

    @property
    def score(self) -> int:
        return self.voice_match_score

    @property
    def generic_phrases(self) -> list[str]:
        return self.issues.generic_phrases

    @property
    def section_issues(self) -> list[str]:
        return self.issues.section_warnings


def _sentence_lengths(text: str) -> list[int]:
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    return [len(s.split()) for s in sentences]


def _extract_body(markdown: str) -> str:
    match = re.search(r"(?is)^##\s*Body\s*$\n(.*?)(?=^##\s+|\Z)", markdown, flags=re.MULTILINE)
    return match.group(1).strip() if match else markdown


def _has_contrast_marker(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in ("however", "but ", "although", "while ", "on the other hand"))


def _has_marketing_tone(text: str) -> bool:
    lowered = text.lower()
    marketing_markers = (
        "must-read",
        "highly recommend",
        "unmissable",
        "exceptional execution",
        "well-crafted addition",
    )
    return any(marker in lowered for marker in marketing_markers)


def _has_repetitive_openings(text: str) -> bool:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    starts: list[str] = []
    for paragraph in paragraphs[:4]:
        words = paragraph.split()
        if words:
            starts.append(words[0].lower())
    return len(starts) >= 3 and len(set(starts[:3])) == 1


def _count_superlatives(text: str) -> int:
    return len(re.findall(r"\b(very|extremely|must-read|highly|always|never)\b", text.lower()))


def evaluate_draft(
    draft_text: str,
    profile: StyleProfile,
    transcript_text: str | None = None,
) -> StyleEvaluation:
    markdown, section_warnings = ensure_required_sections(draft_text)
    generic_hits = detect_generic_phrases(markdown)
    body = _extract_body(markdown)
    missing_counterpoint = not _has_contrast_marker(body)
    marketing_tone = _has_marketing_tone(markdown)
    repetitive_openings = _has_repetitive_openings(body)
    superlative_count = _count_superlatives(markdown)

    style_warnings: list[str] = []
    reasons: list[str] = []
    score = 100

    if generic_hits:
        score -= min(30, 8 * len(generic_hits))
        reasons.append(f"{len(generic_hits)} generic phrases")
    if missing_counterpoint:
        score -= 10
        reasons.append("missing balanced counterpoint")
        style_warnings.append("missing balanced counterpoint")
    if marketing_tone:
        score -= 8
        reasons.append("marketing tone")
        style_warnings.append("marketing tone")
    if repetitive_openings:
        score -= 6
        reasons.append("repetitive openings")
        style_warnings.append("repetitive openings")
    if section_warnings:
        score -= min(20, 6 * len(section_warnings))
        reasons.append("section issues")
        style_warnings.append("section issues")

    lengths = _sentence_lengths(markdown)
    if lengths:
        avg = sum(lengths) / len(lengths)
        profile_avg = float(profile.sentence_rhythm.get("avg_sentence_len", avg))
        if avg > profile_avg * 1.8 or avg < max(4.0, profile_avg * 0.5):
            score -= 10
            reasons.append("sentence rhythm drift")
            style_warnings.append("sentence rhythm drift")

    if superlative_count > 3:
        score -= min(12, superlative_count * 2)
        reasons.append("too many superlatives")
        style_warnings.append("too many superlatives")

    if transcript_text:
        # Keep interface future-ready for transcript grounded checks.
        _ = len(transcript_text)

    score = max(0, min(100, int(score)))
    issues = EvaluationIssues(
        generic_phrases=generic_hits,
        section_warnings=section_warnings,
        style_warnings=style_warnings,
        total_issue_count=len(generic_hits) + len(section_warnings) + len(style_warnings),
    )
    return StyleEvaluation(
        voice_match_score=score,
        issues=issues,
        reasons=reasons[:6],
        missing_balanced_counterpoint=missing_counterpoint,
        marketing_tone=marketing_tone,
        repetitive_openings=repetitive_openings,
        superlative_count=superlative_count,
    )


def needs_rewrite(
    evaluation: StyleEvaluation,
    min_issue_reduction: int = 1,
) -> bool:
    return evaluation.issues.total_issue_count >= min_issue_reduction
