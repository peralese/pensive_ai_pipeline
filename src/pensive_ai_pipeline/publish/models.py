from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class QueueManifest:
    id: str
    created_at: str
    draft_path: str
    source_audio_path: str
    transcript_path: str
    style_profile_path: str
    title: str
    slug: str
    tags: list[str]
    status: str
    published_path: str
    checksum_sha256: str
    image_url: str = ""
    image_alt: str = ""
    blogger_post_id: str = ""
    blogger_post_url: str = ""
    rendered_html_path: str = ""
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload.get("last_error") is None:
            payload.pop("last_error", None)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "QueueManifest":
        return cls(
            id=str(payload["id"]),
            created_at=str(payload.get("created_at", "")),
            draft_path=str(payload.get("draft_path", "")),
            source_audio_path=str(payload.get("source_audio_path", "")),
            transcript_path=str(payload.get("transcript_path", "")),
            style_profile_path=str(payload.get("style_profile_path", "")),
            title=str(payload.get("title", "Untitled Draft")),
            slug=str(payload.get("slug", "untitled")),
            tags=[str(x) for x in payload.get("tags", [])] if isinstance(payload.get("tags"), list) else [],
            status=str(payload.get("status", "queued")),
            published_path=str(payload.get("published_path", "")),
            checksum_sha256=str(payload.get("checksum_sha256", "")),
            image_url=str(payload.get("image_url", "")),
            image_alt=str(payload.get("image_alt", "")),
            blogger_post_id=str(payload.get("blogger_post_id", "")),
            blogger_post_url=str(payload.get("blogger_post_url", "")),
            rendered_html_path=str(payload.get("rendered_html_path", "")),
            last_error=str(payload.get("last_error")) if payload.get("last_error") else None,
        )


@dataclass(slots=True)
class PublishResult:
    id: str
    status: str
    output_path: str
    skipped: bool = False
    external_post_id: str = ""
    external_post_url: str = ""
