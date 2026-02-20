from __future__ import annotations

from pathlib import Path

from pensive_ai_pipeline.utils.files import write_json
from pensive_ai_pipeline.utils.text import slugify


def create_publish_artifact(
    queue_dir: Path,
    draft_id: str,
    markdown_path: Path,
    chosen_title: str,
    approved_at: str,
    status: str,
) -> Path:
    filename = f"{draft_id}_{slugify(chosen_title)}_{status}.json"
    artifact_path = queue_dir / filename
    payload = {
        "draft_id": draft_id,
        "approved_at": approved_at,
        "markdown_path": str(markdown_path),
        "chosen_title": chosen_title,
        "status": status,
    }
    return write_json(artifact_path, payload)
