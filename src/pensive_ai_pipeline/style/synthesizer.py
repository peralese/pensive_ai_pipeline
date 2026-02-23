from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pensive_ai_pipeline.style.profile import StyleProfile
from pensive_ai_pipeline.utils.text import iso_utc_now


@dataclass(slots=True)
class AnchorDoc:
    filename: str
    content: str


def _sentence_lengths(text: str) -> list[int]:
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    return [len(s.split()) for s in sentences]


def _paragraph_lengths(text: str) -> list[int]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return [len(p.split()) for p in paragraphs]


def _basic_stats(anchors: list[AnchorDoc]) -> dict[str, float | int]:
    sentence_lengths: list[int] = []
    paragraph_lengths: list[int] = []
    heading_count = 0
    for anchor in anchors:
        sentence_lengths.extend(_sentence_lengths(anchor.content))
        paragraph_lengths.extend(_paragraph_lengths(anchor.content))
        heading_count += len(re.findall(r"(?m)^#{1,6}\s+", anchor.content))
    avg_sentence = float(sum(sentence_lengths) / len(sentence_lengths)) if sentence_lengths else 14.0
    avg_paragraph = float(sum(paragraph_lengths) / len(paragraph_lengths)) if paragraph_lengths else 65.0
    return {
        "avg_sentence_len": round(avg_sentence, 2),
        "sentence_len_min": min(sentence_lengths) if sentence_lengths else 6,
        "sentence_len_max": max(sentence_lengths) if sentence_lengths else 24,
        "avg_paragraph_words": round(avg_paragraph, 2),
        "heading_count": heading_count,
    }


def default_style_profile(anchor_names: list[str]) -> StyleProfile:
    return StyleProfile(
        version="1.0",
        source_anchors=anchor_names,
        extracted_at=iso_utc_now(),
        voice_rules=[
            "Use first-person reflective perspective.",
            "Be opinionated but fair-minded.",
            "Use concrete references when available.",
            "Prefer clear, concise paragraphs.",
            "Include one balanced counterpoint.",
            "End with practical recommendation.",
            "Use calm analytical tone.",
            "Avoid hype language.",
        ],
        avoid_rules=[
            "Avoid generic praise without evidence.",
            "Avoid marketing tone.",
            "Avoid repetitive sentence openings.",
            "Avoid placeholder phrasing.",
            "Avoid copying anchor phrases verbatim.",
            "Avoid overusing superlatives.",
        ],
        structure_patterns=[
            "Strong opening with immediate position.",
            "Context paragraph before evaluation.",
            "Contrast strengths and limitations.",
            "Quiet but clear recommendation.",
        ],
        tone_markers=["reflective", "grounded", "critical-but-fair", "measured"],
        sentence_rhythm={"avg_sentence_len": 14.0, "sentence_len_min": 6, "sentence_len_max": 24, "avg_paragraph_words": 65.0},
        vocabulary_notes=[
            "Prefer direct language over ornate phrasing.",
            "Use moderate hedging when uncertain.",
            "Keep intensity calibrated.",
            "Favor specific nouns and verbs.",
        ],
        evidence_habits=[
            "Support claims with a concrete example.",
            "Use one contrast statement.",
            "Note tradeoffs explicitly.",
            "Tie recommendation to reader fit.",
        ],
        banned_generic_phrases=[
            "engaging and immersive",
            "well-written",
            "well-paced",
            "must-read",
            "highly recommend",
            "well-developed characters",
        ],
        signature_moves=[
            "One balanced counterpoint.",
            "One personal reflection sentence.",
            "One audience-fit recommendation.",
            "One nuanced caveat before closing.",
        ],
    )


def synthesize_style_profile(
    anchors: list[AnchorDoc],
    llm_client,
    messages_builder,
    min_anchors: int = 2,
) -> StyleProfile:
    anchor_names = [a.filename for a in anchors]
    if len(anchors) < min_anchors:
        return default_style_profile(anchor_names)

    stats = _basic_stats(anchors)
    messages = messages_builder(anchors=anchors, sentence_stats=stats)
    try:
        raw = llm_client.chat(messages)
        payload = json.loads(raw)
    except Exception:
        fallback = default_style_profile(anchor_names)
        fallback.sentence_rhythm.update(stats)
        return fallback

    profile = StyleProfile(
        version=str(payload.get("version", "1.0")),
        source_anchors=anchor_names,
        extracted_at=iso_utc_now(),
        voice_rules=[str(x) for x in payload.get("voice_rules", [])][:20],
        avoid_rules=[str(x) for x in payload.get("avoid_rules", [])][:20],
        structure_patterns=[str(x) for x in payload.get("structure_patterns", [])][:12],
        tone_markers=[str(x) for x in payload.get("tone_markers", [])][:12],
        sentence_rhythm=dict(payload.get("sentence_rhythm", stats)),
        vocabulary_notes=[str(x) for x in payload.get("vocabulary_notes", [])][:12],
        evidence_habits=[str(x) for x in payload.get("evidence_habits", [])][:12],
        banned_generic_phrases=[str(x) for x in payload.get("banned_generic_phrases", [])][:20],
        signature_moves=[str(x) for x in payload.get("signature_moves", [])][:12],
    )
    if not profile.voice_rules:
        return default_style_profile(anchor_names)
    # Ensure local measured stats remain authoritative for rhythm guidance.
    profile.sentence_rhythm = {**stats, **profile.sentence_rhythm}
    return profile
