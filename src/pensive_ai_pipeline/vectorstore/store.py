from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class StoredDocument:
    filename: str
    path: str
    content_hash: str
    mtime: float
    updated_at: str
    embedding: np.ndarray
    dim: int


class SQLiteVectorStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    filename TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    mtime REAL NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL
                )
                """
            )
            columns = [row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()]
            if "mtime" not in columns:
                conn.execute("ALTER TABLE documents ADD COLUMN mtime REAL NOT NULL DEFAULT 0")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_document(
        self,
        filename: str,
        path: str,
        content_hash: str,
        mtime: float,
        embedding: np.ndarray,
    ) -> None:
        vector = np.asarray(embedding, dtype=np.float32)
        updated_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (filename, path, content_hash, mtime, updated_at, embedding, dim)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(filename) DO UPDATE SET
                    path=excluded.path,
                    content_hash=excluded.content_hash,
                    mtime=excluded.mtime,
                    updated_at=excluded.updated_at,
                    embedding=excluded.embedding,
                    dim=excluded.dim
                """,
                (filename, path, content_hash, mtime, updated_at, vector.tobytes(), int(vector.shape[0])),
            )
            conn.commit()

    def get_document(self, filename: str) -> StoredDocument | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT filename, path, content_hash, mtime, updated_at, embedding, dim FROM documents WHERE filename = ?",
                (filename,),
            ).fetchone()
        if not row:
            return None
        embedding = np.frombuffer(row[5], dtype=np.float32)
        return StoredDocument(
            filename=row[0],
            path=row[1],
            content_hash=row[2],
            mtime=float(row[3]),
            updated_at=row[4],
            embedding=embedding,
            dim=row[6],
        )

    def list_documents(self) -> list[StoredDocument]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT filename, path, content_hash, mtime, updated_at, embedding, dim FROM documents"
            ).fetchall()
        docs: list[StoredDocument] = []
        for row in rows:
            docs.append(
                StoredDocument(
                    filename=row[0],
                    path=row[1],
                    content_hash=row[2],
                    mtime=float(row[3]),
                    updated_at=row[4],
                    embedding=np.frombuffer(row[5], dtype=np.float32),
                    dim=row[6],
                )
            )
        return docs

    def list_hashes(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT filename, content_hash FROM documents").fetchall()
        return {name: content_hash for name, content_hash in rows}

    def list_mtimes(self) -> dict[str, float]:
        with self._connect() as conn:
            rows = conn.execute("SELECT filename, mtime FROM documents").fetchall()
        return {name: float(mtime) for name, mtime in rows}

    def list_filenames(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT filename FROM documents").fetchall()
        return [name for (name,) in rows]

    def delete(self, filename: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))
            conn.commit()

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM documents").fetchone()
        return int(row[0] if row else 0)

    def max_updated_at(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(updated_at) FROM documents").fetchone()
        return str(row[0]) if row and row[0] else None

    def set_metadata(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO metadata (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (key, value),
            )
            conn.commit()

    def get_metadata(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else None
