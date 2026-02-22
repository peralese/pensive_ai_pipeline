from pensive_ai_pipeline.llm.prompts import build_draft_messages


def test_prompt_includes_no_placeholder_rule() -> None:
    messages = build_draft_messages(
        transcript_text="A transcript about a thoughtful book review.",
        style_anchors=[{"filename": "post.md", "excerpt": "I write in short, concrete paragraphs."}],
        voice_tone="loose",
    )
    full_prompt = "\n".join(message["content"] for message in messages)
    assert "DO NOT output placeholders" in full_prompt
    assert "Write complete paragraphs and meaningful bullets. Never leave sections empty." in full_prompt
    assert "VOICE PROFILE" in full_prompt
    assert "tone + cadence + structure references" in full_prompt
    assert "Voice tone mode: loose" in full_prompt
