from __future__ import annotations


def _format_style_anchors(style_anchors: list[dict[str, str]]) -> str:
    if not style_anchors:
        return "No style anchors were available."

    sections: list[str] = []
    for idx, anchor in enumerate(style_anchors, start=1):
        filename = anchor.get("filename", f"anchor_{idx}")
        excerpt = anchor.get("excerpt", "").strip()
        sections.append(f"[Anchor {idx}] {filename}\n{excerpt}")
    return "\n\n".join(sections)


def build_draft_messages(
    transcript_text: str,
    style_anchors: list[dict[str, str]],
) -> list[dict[str, str]]:
    anchors_text = _format_style_anchors(style_anchors)
    return [
        {
            "role": "system",
            "content": (
                "You are writing a complete publishable blog post in the author's authentic voice.\n"
                "Operate in WRITING MODE, not instruction mode.\n"
                "Output must be Markdown only.\n\n"
                "DO NOT:\n"
                "- DO NOT output placeholders.\n"
                "- DO NOT output meta-instructions like 'summarize this' or 'highlight that'.\n"
                "- DO NOT output TODO notes.\n"
                "- DO NOT copy style anchor phrasing verbatim.\n\n"
                "Write complete paragraphs and meaningful bullets. Never leave sections empty."
            ),
        },
        {
            "role": "user",
            "content": (
                "Rewrite the transcript as a complete blog post draft with natural narrative flow.\n\n"
                "Style alignment guidance:\n"
                "- Match the tone, pacing, rhythm, and vocabulary style from the anchors.\n"
                "- Use anchors only as stylistic reference.\n"
                "- Do not copy wording from anchors.\n\n"
                f"Style anchors:\n{anchors_text}\n\n"
                "Required output structure (Markdown):\n"
                "# Title\n"
                "## TL;DR\n"
                "- 3-5 bullets with actual substance\n"
                "## Body\n"
                "Complete paragraphs with narrative flow (not a checklist)\n"
                "## Key Takeaways\n"
                "- 3-5 bullets with concrete takeaways\n"
                "## Final Thoughts\n"
                "Real closing paragraph(s)\n"
                "## Tags\n"
                "5-10 tags as a comma-separated line\n"
                "## Authenticity Check\n"
                "Briefly note assumptions or inferred details.\n\n"
                f"Transcript:\n{transcript_text}"
            ),
        },
    ]


def build_placeholder_retry_messages(
    transcript_text: str,
    style_anchors: list[dict[str, str]],
    previous_output: str,
) -> list[dict[str, str]]:
    messages = build_draft_messages(transcript_text, style_anchors)
    messages.append({"role": "assistant", "content": previous_output})
    messages.append(
        {
            "role": "user",
            "content": (
                "Your previous output included placeholders. Rewrite the entire post with fully written "
                "content only. No placeholders, no instructional language, no TODOs."
            ),
        }
    )
    return messages
