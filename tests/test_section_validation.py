from pensive_ai_pipeline.utils.text import ensure_required_sections


def test_ensure_required_sections_detects_missing_tldr_bullets() -> None:
    markdown = (
        "# Title\n\n"
        "## TL;DR\n"
        "- One bullet only\n\n"
        "## Body\n"
        "Paragraph content.\n\n"
        "## Key Takeaways\n"
        "- A\n- B\n- C\n\n"
        "## Final Thoughts\n"
        "Closing.\n\n"
        "## Tags\n"
        "tag1, tag2, tag3, tag4, tag5\n\n"
        "## Authenticity Check\n"
        "No assumptions made.\n"
    )
    _, warnings = ensure_required_sections(markdown)
    assert any("TL;DR must include at least 3 bullet points" in item for item in warnings)


def test_ensure_required_sections_passes_valid_markdown() -> None:
    markdown = (
        "# Strong Title\n\n"
        "## TL;DR\n"
        "- The narrator's restraint is the biggest strength.\n"
        "- The middle section drags but pays off in the ending.\n"
        "- The book works best for readers who like introspective pacing.\n\n"
        "## Body\n"
        "This review reflects on what landed and what did not.\n\n"
        "## Key Takeaways\n"
        "- Character depth carried the story.\n"
        "- The prose style is sharp but uneven.\n"
        "- I would still recommend it for theme-driven readers.\n\n"
        "## Final Thoughts\n"
        "I would recommend this with caveats.\n\n"
        "## Tags\n"
        "books, review, fiction, themes, narration\n\n"
        "## Authenticity Check\n"
        "No assumptions made.\n"
    )
    _, warnings = ensure_required_sections(markdown)
    assert warnings == []


def test_authenticity_check_format_validation() -> None:
    invalid = (
        "# T\n\n## TL;DR\n- a\n- b\n- c\n\n## Body\nx\n\n## Key Takeaways\n- a\n- b\n- c\n\n"
        "## Final Thoughts\nx\n\n## Tags\na,b,c,d,e\n\n## Authenticity Check\nAssumed one thing.\n"
    )
    _, warnings = ensure_required_sections(invalid)
    assert any("Authenticity Check must be exactly" in item for item in warnings)
