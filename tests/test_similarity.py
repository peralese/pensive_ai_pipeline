from pensive_ai_pipeline.voice_alignment.similarity import CorpusDocument, make_excerpt, rank_similar_documents


def test_similarity_ranking_prefers_related_doc() -> None:
    query = "book review character arc emotional ending"
    docs = [
        CorpusDocument(filename="tech.md", text="python api reliability retries request timeout"),
        CorpusDocument(filename="books.md", text="book review on character arc and emotional ending"),
        CorpusDocument(filename="travel.md", text="mountain trip itinerary budget and weather"),
    ]
    ranked = rank_similar_documents(query, docs, top_k=3)
    assert ranked[0].filename == "books.md"
    assert ranked[0].score >= ranked[1].score


def test_excerpt_length_enforced() -> None:
    text = "word " * 600
    excerpt = make_excerpt(text, max_chars=240)
    assert len(excerpt) <= 243
    assert excerpt.endswith("...")
