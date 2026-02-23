from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.publish.blogger_publisher import BloggerPublisher
from pensive_ai_pipeline.publish.file_publisher import FilePublisher
from pensive_ai_pipeline.publish.models import QueueManifest
from pensive_ai_pipeline.utils.files import ensure_dir, read_json, read_text, write_json
from pensive_ai_pipeline.utils.text import iso_utc_now, slugify


def _drafts_dir(settings: Settings) -> Path:
    return ensure_dir(settings.data_dir / "drafts")


def _queue_dir(settings: Settings) -> Path:
    return ensure_dir(settings.data_dir / "publish_queue")


def _published_dir(settings: Settings) -> Path:
    return ensure_dir(settings.data_dir / "published")


def _queue_manifest_path(settings: Settings, manifest_id: str) -> Path:
    return _queue_dir(settings) / f"queue_{manifest_id}.json"


def _iter_queue_paths(settings: Settings) -> list[Path]:
    return sorted(_queue_dir(settings).glob("queue_*.json"), key=lambda p: p.stat().st_mtime)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8192)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def parse_title_from_md(path: Path) -> str:
    for line in read_text(path).splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            return title or "Untitled Draft"
    return "Untitled Draft"


def parse_tags_from_md(path: Path) -> list[str]:
    content = read_text(path)
    match = re.search(r"(?is)^##\s*Tags\s*$\n(.*?)(?=^##\s+|\Z)", content, flags=re.MULTILINE)
    if not match:
        return []
    block = match.group(1).strip()
    tags: list[str] = []
    for line in block.splitlines():
        raw = line.strip().lstrip("- ").strip()
        for item in raw.split(","):
            cleaned = item.strip()
            if cleaned:
                tags.append(cleaned)
    deduped: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        token = tag.lower()
        if token not in seen:
            seen.add(token)
            deduped.append(tag)
    return deduped[:20]


def _resolve_draft_manifest(
    settings: Settings,
    draft_id: str | None = None,
    draft_path: Path | None = None,
    use_last: bool = False,
) -> tuple[Path, dict[str, object]]:
    if use_last:
        manifests = sorted(_drafts_dir(settings).glob("draft_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not manifests:
            raise FileNotFoundError("No draft manifests found.")
        chosen = manifests[0]
        return chosen, read_json(chosen)
    if draft_id:
        matches = sorted(_drafts_dir(settings).glob(f"draft_*_{draft_id}.json"))
        if not matches:
            raise FileNotFoundError(f"Draft manifest not found for id={draft_id}.")
        return matches[0], read_json(matches[0])
    if draft_path:
        manifest = draft_path.with_suffix(".json")
        if not manifest.exists():
            raise FileNotFoundError(f"Draft manifest not found for path: {draft_path}")
        return manifest, read_json(manifest)
    raise ValueError("Provide draft_id, draft_path, or use_last=True.")


def _manifest_from_payload(payload: dict[str, object]) -> QueueManifest:
    return QueueManifest.from_dict(payload)


def _find_existing_for_draft(settings: Settings, draft_path: Path) -> tuple[Path, QueueManifest] | None:
    target = str(draft_path)
    for path in _iter_queue_paths(settings):
        manifest = _manifest_from_payload(read_json(path))
        if manifest.draft_path == target:
            return path, manifest
    return None


def list_draft_manifests(settings: Settings, limit: int = 10, show_all: bool = False) -> list[dict[str, object]]:
    manifests = sorted(_drafts_dir(settings).glob("draft_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    selected = manifests if show_all else manifests[:limit]
    return [read_json(path) for path in selected]


def latest_draft_path(settings: Settings) -> Path:
    manifests = sorted(_drafts_dir(settings).glob("draft_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not manifests:
        raise FileNotFoundError("No drafts found.")
    payload = read_json(manifests[0])
    return Path(str(payload.get("draft_path", payload.get("markdown_path", ""))))


def approve_draft(
    settings: Settings,
    draft_id: str | None = None,
    draft_path: Path | None = None,
    use_last: bool = False,
    force: bool = False,
    image_url: str | None = None,
    image_alt: str | None = None,
) -> Path:
    manifest_path, draft_manifest = _resolve_draft_manifest(settings, draft_id=draft_id, draft_path=draft_path, use_last=use_last)
    markdown_path = Path(str(draft_manifest.get("draft_path", draft_manifest.get("markdown_path", ""))))
    if not markdown_path.exists():
        raise FileNotFoundError(f"Draft markdown not found: {markdown_path}")

    checksum = sha256_file(markdown_path)
    existing = _find_existing_for_draft(settings, markdown_path)
    if existing and not force:
        if image_url is not None or image_alt is not None:
            existing_path, existing_manifest = existing
            if image_url is not None:
                existing_manifest.image_url = image_url
            if image_alt is not None:
                existing_manifest.image_alt = image_alt
            write_json(existing_path, existing_manifest.to_dict())
        return existing[0]

    title = parse_title_from_md(markdown_path)
    slug = slugify(title)[:80] or f"draft-{uuid.uuid4().hex[:8]}"
    tags = parse_tags_from_md(markdown_path)
    transcript_path = str(draft_manifest.get("transcript_paths", {}).get("json", "")) if isinstance(draft_manifest.get("transcript_paths"), dict) else ""

    queue_id = str(draft_manifest.get("id") or uuid.uuid4())
    queue_manifest = QueueManifest(
        id=queue_id,
        created_at=iso_utc_now(),
        draft_path=str(markdown_path),
        source_audio_path=str(draft_manifest.get("audio_path", "")),
        transcript_path=transcript_path,
        style_profile_path=str(draft_manifest.get("style_profile_path", "")),
        title=title,
        slug=slug,
        tags=tags,
        status="queued",
        published_path="",
        checksum_sha256=checksum,
        image_url=image_url or "",
        image_alt=image_alt or "",
        last_error=None,
    )
    queue_path = _queue_manifest_path(settings, queue_id)
    write_json(queue_path, queue_manifest.to_dict())

    draft_manifest["status"] = "approved"
    write_json(manifest_path, draft_manifest)
    return queue_path


def list_queue_items(settings: Settings, include_published: bool = True) -> list[dict[str, object]]:
    manifests = [read_json(path) for path in _iter_queue_paths(settings)]
    if include_published:
        return manifests
    return [item for item in manifests if str(item.get("status")) == "queued"]


def queue_counts(items: list[dict[str, object]]) -> dict[str, int]:
    queued = sum(1 for item in items if str(item.get("status")) == "queued")
    published = sum(1 for item in items if str(item.get("status")) == "published")
    return {"queued": queued, "published": published, "total": len(items)}


def _resolve_queue_manifest(settings: Settings, queue_id: str | None = None, last_approved: bool = False) -> tuple[Path, QueueManifest]:
    if queue_id:
        path = _queue_manifest_path(settings, queue_id)
        if not path.exists():
            raise FileNotFoundError(f"Queue item not found: {queue_id}")
        return path, _manifest_from_payload(read_json(path))

    items = [
        (path, _manifest_from_payload(read_json(path)))
        for path in _iter_queue_paths(settings)
    ]
    if last_approved:
        queued_items = [(path, item) for path, item in items if item.status == "queued"]
        if not queued_items:
            raise FileNotFoundError("No queued publish items found.")
        return queued_items[-1]
    raise ValueError("Provide queue_id or last_approved=True.")


def publish_queue_item(
    settings: Settings,
    queue_id: str | None = None,
    draft_id: str | None = None,
    last_approved: bool = False,
    force: bool = False,
    overwrite: bool = False,
    target: str | None = None,
) -> Path:
    chosen_id = queue_id or draft_id
    manifest_path, manifest = _resolve_queue_manifest(settings, queue_id=chosen_id, last_approved=last_approved)
    draft_path = Path(manifest.draft_path)
    if not draft_path.exists():
        manifest.last_error = f"Draft not found: {draft_path}"
        write_json(manifest_path, manifest.to_dict())
        raise FileNotFoundError(manifest.last_error)

    current_checksum = sha256_file(draft_path)
    if manifest.status == "published" and current_checksum == manifest.checksum_sha256 and not force:
        return Path(manifest.published_path) if manifest.published_path else Path(_published_dir(settings) / f"{manifest.slug}.md")
    if current_checksum != manifest.checksum_sha256 and not force:
        manifest.last_error = "Draft changed since approval; run approve again or publish --force"
        write_json(manifest_path, manifest.to_dict())
        raise ValueError(manifest.last_error)

    markdown = read_text(draft_path)
    selected_target = (target or settings.publish_target or "file").strip().lower()
    if selected_target not in {"file", "blogger"}:
        raise ValueError(f"Unsupported publish target: {selected_target}")
    if selected_target == "file":
        publisher = FilePublisher(_published_dir(settings))
    else:
        publisher = BloggerPublisher(
            blog_id=settings.blogger_blog_id,
            client_secrets_path=Path(settings.blogger_client_secrets) if settings.blogger_client_secrets else Path(""),
            token_path=settings.blogger_token_path,
        )
    try:
        result = publisher.publish(manifest, markdown, overwrite=overwrite or force)
    except Exception as exc:
        manifest.last_error = str(exc)
        write_json(manifest_path, manifest.to_dict())
        raise

    manifest.status = "published"
    manifest.published_path = result.output_path
    if result.external_post_id:
        manifest.blogger_post_id = result.external_post_id
    if result.external_post_url:
        manifest.blogger_post_url = result.external_post_url
    manifest.checksum_sha256 = current_checksum
    manifest.last_error = None
    write_json(manifest_path, manifest.to_dict())

    source_manifest = draft_path.with_suffix(".json")
    if source_manifest.exists():
        payload = read_json(source_manifest)
        payload["status"] = "published"
        write_json(source_manifest, payload)
    return Path(result.output_path)


def publish_all(
    settings: Settings,
    force: bool = False,
    overwrite: bool = False,
    target: str | None = None,
) -> tuple[list[Path], list[tuple[str, str]]]:
    outputs: list[Path] = []
    failures: list[tuple[str, str]] = []
    queue_items = [
        (path, _manifest_from_payload(read_json(path)))
        for path in _iter_queue_paths(settings)
    ]
    queue_items = [(path, item) for path, item in queue_items if item.status == "queued"]

    def _sort_key(entry: tuple[Path, QueueManifest]) -> str:
        return entry[1].created_at

    for _, item in sorted(queue_items, key=_sort_key):
        try:
            outputs.append(
                publish_queue_item(
                    settings=settings,
                    queue_id=item.id,
                    force=force,
                    overwrite=overwrite,
                    target=target,
                )
            )
        except Exception as exc:  # noqa: BLE001
            failures.append((item.id, str(exc)))
            path = _queue_manifest_path(settings, item.id)
            payload = read_json(path)
            payload["last_error"] = str(exc)
            write_json(path, payload)
    return outputs, failures


def queue_status_json(settings: Settings, limit: int = 10) -> str:
    items = list_queue_items(settings, include_published=True)
    counts = queue_counts(items)
    recent = sorted(items, key=lambda i: str(i.get("created_at", "")), reverse=True)[:limit]
    payload = {"counts": counts, "recent": recent}
    return json.dumps(payload, indent=2)
