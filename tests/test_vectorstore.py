from pathlib import Path

import numpy as np

from pensive_ai_pipeline.vectorstore.store import SQLiteVectorStore


def test_vectorstore_roundtrip_embedding(tmp_path: Path) -> None:
    db_path = tmp_path / "vectors.sqlite"
    store = SQLiteVectorStore(db_path)
    vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    store.upsert_document(
        filename="doc1.md",
        path=str(tmp_path / "doc1.md"),
        content_hash="abc",
        mtime=123.0,
        embedding=vector,
    )

    loaded = store.get_document("doc1.md")
    assert loaded is not None
    assert loaded.dim == 3
    assert loaded.embedding.dtype == np.float32
    assert np.allclose(loaded.embedding, vector)
    assert loaded.mtime == 123.0
