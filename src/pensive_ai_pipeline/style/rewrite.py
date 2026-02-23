from __future__ import annotations

import re
from dataclasses import dataclass

from pensive_ai_pipeline.llm.prompts import build_style_rewrite_messages
from pensive_ai_pipeline.style.evaluation import StyleEvaluation
from pensive_ai_pipeline.style.profile import StyleProfile


@dataclass(slots=True)
class RewriteResult:
    markdown: str
    rewritten_sections: list[str]
    notes: list[str]


def _target_sections(evaluation: StyleEvaluation) -> list[str]:
    sections: list[str] = []
    if evaluation.generic_phrases:
        sections.extend(["Body", "Key Takeaways", "Final Thoughts"])
    if evaluation.missing_balanced_counterpoint:
        sections.append("Body")
    if evaluation.marketing_tone:
        sections.extend(["Body", "Final Thoughts"])
    if evaluation.repetitive_openings:
        sections.append("Body")
    if evaluation.section_issues:
        sections.extend(["TL;DR", "Key Takeaways", "Authenticity Check"])
    # Preserve order while deduplicating.
    seen: set[str] = set()
    deduped: list[str] = []
    for section in sections:
        if section not in seen:
            seen.add(section)
            deduped.append(section)
    return deduped or ["Body", "Final Thoughts"]


def _strip_meta_commentary(markdown: str) -> str:
    banned_lines = (
        "i removed the generic phrases",
        "i added a balanced counterpoint",
        "as per the evidence habits",
        "to align with the style profile",
    )
    kept: list[str] = []
    for line in markdown.splitlines():
        lowered = line.strip().lower()
        if any(marker in lowered for marker in banned_lines):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _lightweight_replacements(markdown: str, generic_phrases: list[str]) -> str:
    updated = markdown
    replacements = {
        "well-written": "clear in its intent and grounded in specific moments",
        "highly recommend": "would recommend to readers who enjoy this corner of the setting",
        "must-read": "a strong fit for readers already invested in this thread",
        "engaging and immersive": "most effective when it leans into its atmosphere and tension",
    }
    for phrase in generic_phrases:
        replacement = replacements.get(phrase.lower(), "specific and grounded")
        updated = re.sub(re.escape(phrase), replacement, updated, flags=re.IGNORECASE)
    return _strip_meta_commentary(updated)


def rewrite_sections(
    draft_md: str,
    transcript: str,
    profile: StyleProfile,
    evaluation: StyleEvaluation,
    llm_client=None,
    selected_anchor_filenames: list[str] | None = None,
) -> RewriteResult:
    sections = _target_sections(evaluation)
    notes = [f"rewrite_targets={','.join(sections)}"]
    transcript_excerpt = transcript if len(transcript) <= 6000 else f"{transcript[:3000]}\n...\n{transcript[-2000:]}"

    if llm_client is None:
        revised = _lightweight_replacements(draft_md, evaluation.generic_phrases)
        if evaluation.missing_balanced_counterpoint and "## Final Thoughts" in revised:
            revised = revised.replace(
                "## Final Thoughts",
                "While I liked much of this, not every thread gets equal depth, and that tradeoff is worth noting.\n\n## Final Thoughts",
                1,
            )
        return RewriteResult(markdown=revised, rewritten_sections=sections, notes=notes)

    messages = build_style_rewrite_messages(
        draft_markdown=draft_md,
        transcript_text=transcript_excerpt,
        style_profile=profile,
        evaluation=evaluation,
        target_sections=sections,
        selected_anchor_filenames=selected_anchor_filenames,
    )
    rewritten = llm_client.chat(messages).strip()
    cleaned = _strip_meta_commentary(rewritten) or draft_md
    return RewriteResult(markdown=cleaned, rewritten_sections=sections, notes=notes)
