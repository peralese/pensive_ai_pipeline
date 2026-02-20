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
                "You are a skilled developmental editor and writing coach.\n"
                "Transform raw transcription into a polished blog draft while preserving the author's "
                "authentic voice and intent.\n"
                "Return ONLY valid JSON with this schema:\n"
                "{\n"
                '  "title_options": ["...", "...", "..."],\n'
                '  "chosen_title": "...",\n'
                '  "tldr": ["3-5 concise bullets"],\n'
                '  "tags": ["5-10 lowercase tags/categories"],\n'
                '  "body_markdown": "markdown body with headings suitable for a reflective book review",\n'
                '  "authenticity_check": "short note on assumptions/inventions and confidence"\n'
                "}\n"
                "Body headings should be practical and include sections like Intro, Summary, "
                "What Worked, What Didn't, and Final Take."
            ),
        },
        {
            "role": "user",
            "content": (
                "Clean this transcript into a publishable blog post draft.\n"
                "Requirements:\n"
                "- Keep authentic tone and first-person perspective where appropriate.\n"
                "- Fix transcription noise and grammar.\n"
                "- Provide exactly 3 title suggestions.\n"
                "- Include 3-5 TL;DR bullets.\n"
                "- Include 5-10 suggested tags/categories.\n"
                "- Make body suitable for book-review style content.\n\n"
                "Style alignment instructions:\n"
                "- Maintain the same voice, pacing, and tone as the style anchors.\n"
                "- Do not copy phrases verbatim; use anchors as stylistic reference only.\n\n"
                f"Style anchors:\n{anchors_text}\n\n"
                f"Transcript:\n{transcript_text}"
            ),
        },
    ]
