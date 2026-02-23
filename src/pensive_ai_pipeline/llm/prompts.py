from __future__ import annotations

from pensive_ai_pipeline.style.evaluation import StyleEvaluation
from pensive_ai_pipeline.style.profile import StyleProfile
from pensive_ai_pipeline.style.synthesizer import AnchorDoc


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
    draft_style: str = "book_review",
    voice_tone: str = "balanced",
    style_profile: StyleProfile | None = None,
) -> list[dict[str, str]]:
    anchors_text = _format_style_anchors(style_anchors)
    profile_block = style_profile.to_prompt_block() if style_profile else "VOICE CONSTRAINTS: none"
    style_instructions = (
        "Target style: book review.\n"
        "- Include only a brief plot/context setup (max one short paragraph) when transcript supports it.\n"
        "- Prioritize evaluation: themes, writing quality, narration/performance (if audiobook), and recommendation."
    )
    if draft_style != "book_review":
        style_instructions = "Target style: book review."

    tone_guidance = {
        "strict": (
            "- Keep language precise and formal-leaning.\n"
            "- Prioritize clarity over personality flourishes.\n"
            "- Keep subjectivity measured and restrained."
        ),
        "balanced": (
            "- Keep language clear but naturally conversational in places.\n"
            "- Allow mild subjectivity and occasional informal phrasing where it feels authentic.\n"
            "- Aim for polished-enough writing without sounding mechanically refined."
        ),
        "loose": (
            "- Use a more conversational and slightly informal voice.\n"
            "- Allow small rough edges and natural phrasing if they feel human.\n"
            "- Prioritize personality and directness over formal polish."
        ),
    }.get(voice_tone, "")

    return [
        {
            "role": "system",
            "content": (
                "You are writing a complete publishable blog post in the author's authentic voice.\n"
                "Operate in WRITING MODE, not instruction mode.\n"
                "Output must be Markdown only.\n\n"
                "VOICE PROFILE:\n"
                "- thoughtful, reflective, slightly analytical\n"
                "- personal but not overly casual\n"
                "- avoids hype and marketing language\n"
                "- uses concrete examples from the transcript when available\n"
                "- concise paragraphs with clear transitions\n"
                "- occasional mild rhetorical framing (for example: 'what surprised me was...')\n"
                "- varies sentence rhythm and avoids repetitive phrasing\n\n"
                "DO NOT:\n"
                "- DO NOT output placeholders.\n"
                "- DO NOT output meta-instructions like 'summarize this' or 'highlight that'.\n"
                "- DO NOT output TODO notes.\n"
                "- DO NOT write like a template or report.\n"
                "- DO NOT copy style anchor phrasing verbatim.\n\n"
                "Write complete paragraphs and meaningful bullets. Never leave sections empty.\n"
                "Interpret and reflect, not just summarize.\n"
                "Avoid generic praise unless supported by transcript details.\n"
                "If a sentence could apply to almost any book, rewrite it to include specific details from the transcript.\n"
                "Do not use generic review phrases such as: engaging and immersive, well-written, well-paced, must-read, highly recommend.\n"
                "If such phrasing appears, rewrite it with specific, contextual observations.\n"
                "Avoid overly refined phrases like: well-crafted addition, exceptional execution.\n"
                "Use simpler, more direct language when possible.\n\n"
                "Humanization rules:\n"
                "- Avoid overly uniform sentence structure; mix short and medium-length sentences.\n"
                "- Slight natural variation in phrasing is encouraged.\n"
                "- Occasional informal wording is acceptable if natural.\n"
                "- Avoid sounding like a professional review publication.\n"
                "- Slight imperfection is acceptable; not every sentence must sound polished."
            ),
        },
        {
            "role": "user",
            "content": (
                "Rewrite the transcript as a complete blog post draft with natural narrative flow.\n\n"
                "Style alignment guidance:\n"
                "- Use anchors as tone + cadence + structure references only.\n"
                "- Borrow paragraph length and pacing patterns.\n"
                "- Borrow how the author transitions between ideas.\n"
                "- Borrow how the author expresses evaluation and recommendation.\n"
                "- Do not copy anchor wording verbatim.\n\n"
                f"Style anchors:\n{anchors_text}\n\n"
                f"{profile_block}\n\n"
                f"{style_instructions}\n\n"
                f"Voice tone mode: {voice_tone}\n"
                f"{tone_guidance}\n\n"
                "Writing constraints:\n"
                "- Anti-generic language rule: avoid vague phrases like 'engaging and well-paced', "
                "'well-developed characters', or 'excellent performance' unless you explain specific evidence.\n"
                "- Include at least 2-3 reflective statements grounded in transcript content "
                "(e.g., 'What stood out to me...', 'One thing I found particularly interesting...', "
                "'I was surprised by...').\n"
                "- Stronger opinion allowance: mild subjectivity is welcome (e.g., 'I think...', 'For me...', "
                "'What didn't quite land...').\n"
                "- Analytical depth rule: explain why something works or does not work, not just that it does.\n"
                "- Voice consistency rule: maintain a thoughtful, measured tone and avoid marketing copy.\n"
                "- Include at least one balanced or contrasting statement (e.g., while X works well, Y is less explored) if supported by transcript.\n"
                "- Section differentiation rule: TL;DR = high-level summary only; Body = detailed narrative and reflection; "
                "Key Takeaways = distilled insights and recommendations, not a restatement of TL;DR.\n"
                "- TL;DR must contain 3-5 insight-driven bullet points.\n"
                "- Each TL;DR bullet should reflect a meaningful takeaway or interpretation, not basic description.\n"
                "- TL;DR bullets should sound conversational rather than overly formal.\n"
                "- Key Takeaways must include 3-5 substantive bullets.\n"
                "- If transcript lacks detail, acknowledge missing details rather than inventing facts.\n\n"
                "Write the post directly. Do not explain what you are doing. Do not outline. Do not add meta commentary.\n"
                "Use first-person perspective consistent with the author.\n"
                "Required output structure (Markdown):\n"
                "# Title\n"
                "## TL;DR\n"
                "- 3-5 bullets with actual substance\n"
                "## Body\n"
                "Complete paragraphs with narrative flow (not a checklist or report)\n"
                "## Key Takeaways\n"
                "- 3-5 bullets with concrete takeaways\n"
                "## Final Thoughts\n"
                "Real closing paragraph(s) with a nuanced recommendation, audience fit, and at least one qualifying statement\n"
                "## Tags\n"
                "5-10 tags as a comma-separated line\n"
                "## Authenticity Check\n"
                "If no assumptions were needed, output exactly: No assumptions made.\n"
                "If assumptions were needed, use bullet lines and prefix each with: Assumed: ...\n\n"
                f"Transcript:\n{transcript_text}"
            ),
        },
    ]


def build_placeholder_retry_messages(
    transcript_text: str,
    style_anchors: list[dict[str, str]],
    previous_output: str,
    draft_style: str = "book_review",
    voice_tone: str = "balanced",
    style_profile: StyleProfile | None = None,
) -> list[dict[str, str]]:
    messages = build_draft_messages(
        transcript_text,
        style_anchors,
        draft_style=draft_style,
        voice_tone=voice_tone,
        style_profile=style_profile,
    )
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


def build_section_repair_messages(
    transcript_text: str,
    style_anchors: list[dict[str, str]],
    previous_output: str,
    warnings: list[str],
    draft_style: str = "book_review",
    voice_tone: str = "balanced",
    style_profile: StyleProfile | None = None,
) -> list[dict[str, str]]:
    messages = build_draft_messages(
        transcript_text,
        style_anchors,
        draft_style=draft_style,
        voice_tone=voice_tone,
        style_profile=style_profile,
    )
    messages.append({"role": "assistant", "content": previous_output})
    issues = "\n".join(f"- {item}" for item in warnings)
    messages.append(
        {
            "role": "user",
            "content": (
                "Repair only the missing or malformed sections listed below. Keep the rest of the draft intact. "
                "Do not rewrite the entire post.\n"
                f"Issues to fix:\n{issues}\n"
                "Return full Markdown with all required sections complete."
            ),
        }
    )
    return messages


def build_style_profile_messages(
    anchors: list[AnchorDoc],
    sentence_stats: dict[str, float | int],
) -> list[dict[str, str]]:
    anchor_block = "\n\n".join(f"[{a.filename}]\n{a.content[:4000]}" for a in anchors)
    return [
        {
            "role": "system",
            "content": (
                "You extract writing style patterns from anchor documents.\n"
                "Do not quote phrases verbatim. Summarize patterns only.\n"
                "Return ONLY valid JSON with keys: version, voice_rules, avoid_rules, structure_patterns, "
                "tone_markers, sentence_rhythm, vocabulary_notes, evidence_habits, banned_generic_phrases, signature_moves.\n"
                "Include at least: 8 voice_rules, 6 avoid_rules, 4 structure_patterns, 4 tone_markers, "
                "4 evidence_habits, 6 banned_generic_phrases.\n"
                "User voice: reflective, grounded, opinionated but fair; avoid hype."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Sentence rhythm baseline stats: {sentence_stats}\n\n"
                f"Anchor documents:\n{anchor_block}"
            ),
        },
    ]


def build_style_polish_messages(
    draft_markdown: str,
    style_profile: StyleProfile,
    issues: list[str],
    strictness: str,
) -> list[dict[str, str]]:
    issue_block = "\n".join(f"- {i}" for i in issues) if issues else "- none"
    return [
        {
            "role": "system",
            "content": (
                "You are a style polish editor.\n"
                "Rewrite only where needed to align with the provided style profile.\n"
                "Preserve factual content and structure. Output markdown only."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Strictness: {strictness}\n\n"
                f"{style_profile.to_prompt_block()}\n\n"
                f"Detected issues:\n{issue_block}\n\n"
                f"Draft:\n{draft_markdown}"
            ),
        },
    ]


def build_style_rewrite_messages(
    draft_markdown: str,
    transcript_text: str,
    style_profile: StyleProfile,
    evaluation: StyleEvaluation,
    target_sections: list[str],
    selected_anchor_filenames: list[str] | None = None,
) -> list[dict[str, str]]:
    reasons = ", ".join(evaluation.reasons) if evaluation.reasons else "none"
    generic = ", ".join(evaluation.generic_phrases) if evaluation.generic_phrases else "none"
    targets = ", ".join(target_sections)
    anchors = ", ".join(selected_anchor_filenames or []) or "none"
    return [
        {
            "role": "system",
            "content": (
                "You are revising a markdown blog draft to align with the author's style profile.\n"
                "Perform targeted edits only in the requested sections.\n"
                "Preserve all required headings and overall structure.\n"
                "Output markdown only.\n"
                "Do not use code fences.\n"
                "No meta commentary.\n"
                "Do not mention the pipeline, prompts, or edits you made.\n"
                "Do not invent facts or plot points not supported by transcript."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Target sections to rewrite: {targets}\n"
                f"Current evaluation score: {evaluation.voice_match_score}\n"
                f"Reasons: {reasons}\n"
                f"Generic phrases detected: {generic}\n\n"
                f"Selected style anchors: {anchors}\n\n"
                "Constraints:\n"
                "- Use first-person reflective voice.\n"
                "- Replace generic praise with specific observations tied to transcript.\n"
                "- Keep paragraphs concise and naturally varied.\n"
                "- If a balanced counterpoint is missing, add one concise counterpoint in Body (no new heading).\n"
                "- Ensure required sections/headings remain present and valid.\n"
                "- Keep TL;DR and Key Takeaways substantive, not repetitive.\n\n"
                f"{style_profile.to_prompt_block()}\n\n"
                f"Transcript source:\n{transcript_text}\n\n"
                f"Draft to revise:\n{draft_markdown}"
            ),
        },
    ]
