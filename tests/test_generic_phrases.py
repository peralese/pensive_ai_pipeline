from pensive_ai_pipeline.utils.text import detect_generic_phrases


def test_detect_generic_phrases_finds_expected_terms() -> None:
    text = (
        "The book is engaging and immersive, well-written, and highly recommend for most readers. "
        "It is also engaging and well-paced with well-developed characters. A must-read."
    )
    found = detect_generic_phrases(text)
    assert "engaging and immersive" in found
    assert "well-written" in found
    assert "highly recommend" in found
    assert "engaging and well-paced" in found
    assert "well-developed characters" in found
    assert "must-read" in found


def test_detect_generic_phrases_empty_when_specific() -> None:
    text = "What stood out to me was how the final chapter reframed the narrator's earlier hesitation."
    assert detect_generic_phrases(text) == []
