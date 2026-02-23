from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.utils.files import read_text
from pensive_ai_pipeline.vectorstore.embeddings import OpenAIEmbeddingsClient
from pensive_ai_pipeline.vectorstore.store import SQLiteVectorStore

ALLOWED_CORPUS_EXTENSIONS = {".md", ".txt"}


@dataclass(slots=True)
class IndexStats:
    total_docs: int
    indexed: int
    skipped_unchanged: int
    removed: int


@dataclass(slots=True)
class CorpusFileInfo:
    path: str
    size: int
    mtime: float
    sha256: str | None


@dataclass(slots=True)
class IndexedDocInfo:
    path: str
    content_hash: str
    mtime: float
    updated_at: str


@dataclass(slots=True)
class CorpusDiff:
    added: list[str]
    removed: list[str]
    modified: list[str]
    unchanged_count: int


def _iter_corpus_files(settings: Settings) -> list[Path]:
    corpus_dir = settings.corpus_dir
    if not corpus_dir.exists():
        return []
    files = [p for p in sorted(corpus_dir.iterdir()) if p.is_file() and p.suffix.lower() in ALLOWED_CORPUS_EXTENSIONS]
    return files[: settings.corpus_max_docs]


def _hash_content(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_corpus_manifest(
    corpus_dir: Path,
    max_files: int = 500,
    stale_check: str = "hash",
) -> dict[str, CorpusFileInfo]:
    if not corpus_dir.exists():
        return {}
    files = [p for p in sorted(corpus_dir.iterdir()) if p.is_file() and p.suffix.lower() in ALLOWED_CORPUS_EXTENSIONS]
    manifest: dict[str, CorpusFileInfo] = {}
    for path in files[:max_files]:
        stat = path.stat()
        sha = None
        if stale_check == "hash":
            sha = _hash_content(read_text(path))
        manifest[path.name] = CorpusFileInfo(
            path=str(path),
            size=int(stat.st_size),
            mtime=float(stat.st_mtime),
            sha256=sha,
        )
    return manifest


def load_index_manifest(store: SQLiteVectorStore) -> dict[str, IndexedDocInfo]:
    manifest: dict[str, IndexedDocInfo] = {}
    for doc in store.list_documents():
        manifest[doc.filename] = IndexedDocInfo(
            path=doc.path,
            content_hash=doc.content_hash,
            mtime=doc.mtime,
            updated_at=doc.updated_at,
        )
    return manifest


def diff_manifests(
    corpus_manifest: dict[str, CorpusFileInfo],
    index_manifest: dict[str, IndexedDocInfo],
    stale_check: str = "hash",
) -> CorpusDiff:
    corpus_names = set(corpus_manifest.keys())
    index_names = set(index_manifest.keys())
    added = sorted(corpus_names - index_names)
    removed = sorted(index_names - corpus_names)
    modified: list[str] = []
    unchanged = 0

    for name in sorted(corpus_names & index_names):
        corpus_item = corpus_manifest[name]
        index_item = index_manifest[name]
        changed = False
        if stale_check == "hash":
            changed = corpus_item.sha256 != index_item.content_hash
        else:
            changed = abs(corpus_item.mtime - index_item.mtime) > 1e-6
        if changed:
            modified.append(name)
        else:
            unchanged += 1

    return CorpusDiff(
        added=added,
        removed=removed,
        modified=modified,
        unchanged_count=unchanged,
    )


def is_index_stale(store: SQLiteVectorStore, settings: Settings) -> tuple[bool, CorpusDiff]:
    corpus_manifest = compute_corpus_manifest(
        corpus_dir=settings.corpus_dir,
        max_files=settings.auto_reindex_max_files,
        stale_check=settings.corpus_stale_check,
    )
    index_manifest = load_index_manifest(store)
    diff = diff_manifests(corpus_manifest, index_manifest, stale_check=settings.corpus_stale_check)
    stale = bool(diff.added or diff.removed or diff.modified)
    return stale, diff


def index_corpus(
    settings: Settings,
    force: bool = False,
    store: SQLiteVectorStore | None = None,
    embedder: OpenAIEmbeddingsClient | None = None,
) -> IndexStats:
    vector_store = store or SQLiteVectorStore(settings.vectorstore_path)
    embeddings_client = embedder or OpenAIEmbeddingsClient(
        api_key=settings.openai_api_key,
        model=settings.openai_embedding_model,
        batch_size=settings.embeddings_batch_size,
        max_chars_per_doc=settings.embeddings_max_chars_per_doc,
    )
    files = _iter_corpus_files(settings)
    existing_hashes = vector_store.list_hashes()
    current_names = {path.name for path in files}
    removed = 0

    for filename in vector_store.list_filenames():
        if filename not in current_names:
            vector_store.delete(filename)
            removed += 1

    indexed = 0
    skipped = 0

    for path in files:
        content = read_text(path)
        content_hash = _hash_content(content)
        unchanged = existing_hashes.get(path.name) == content_hash
        if unchanged and not force:
            skipped += 1
            continue
        embedding = embeddings_client.embed_texts([content])[0]
        vector_store.upsert_document(
            filename=path.name,
            path=str(path),
            content_hash=content_hash,
            mtime=float(path.stat().st_mtime),
            embedding=embedding,
        )
        indexed += 1

    vector_store.set_metadata("embedding_model", embeddings_client.model)
    return IndexStats(total_docs=len(files), indexed=indexed, skipped_unchanged=skipped, removed=removed)


def rebuild_index(
    settings: Settings,
    store: SQLiteVectorStore | None = None,
    embedder: OpenAIEmbeddingsClient | None = None,
) -> IndexStats:
    return index_corpus(settings=settings, force=True, store=store, embedder=embedder)
