from pensive_ai_pipeline.utils.text import contains_placeholders


def test_contains_placeholders_true() -> None:
    text = "## Summary\nSummarize the main argument and themes before publishing."
    assert contains_placeholders(text) is True


def test_contains_placeholders_false() -> None:
    text = (
        "## Summary\n"
        "The author argues that the core value of the book is its practical framing, "
        "and the final chapter lands with a clear, actionable conclusion."
    )
    assert contains_placeholders(text) is False
