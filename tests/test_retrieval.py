from pathlib import Path

import numpy as np

from pensive_ai_pipeline.vectorstore.retrieval import retrieve_top_k
from pensive_ai_pipeline.vectorstore.store import SQLiteVectorStore


class FakeEmbedder:
    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        return [np.array([1.0, 0.0], dtype=np.float32) for _ in texts]


def test_retrieval_top_k_ordering(tmp_path: Path) -> None:
    store = SQLiteVectorStore(tmp_path / "vectors.sqlite")
    store.upsert_document("a.md", str(tmp_path / "a.md"), "ha", 1.0, np.array([1.0, 0.0], dtype=np.float32))
    store.upsert_document("b.md", str(tmp_path / "b.md"), "hb", 1.0, np.array([0.5, 0.5], dtype=np.float32))
    store.upsert_document("c.md", str(tmp_path / "c.md"), "hc", 1.0, np.array([0.0, 1.0], dtype=np.float32))

    docs = retrieve_top_k("query", k=2, embedder=FakeEmbedder(), store=store)
    assert [doc.filename for doc in docs] == ["a.md", "b.md"]
    assert docs[0].score >= docs[1].score
