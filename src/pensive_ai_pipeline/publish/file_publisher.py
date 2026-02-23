from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from pensive_ai_pipeline.publish.models import PublishResult, QueueManifest
from pensive_ai_pipeline.publish.publisher import Publisher
from pensive_ai_pipeline.utils.files import ensure_dir, read_text, write_text


class FilePublisher(Publisher):
    def __init__(self, output_dir: Path) -> None:
        self._output_dir = ensure_dir(output_dir)

    def _with_frontmatter(self, item: QueueManifest, markdown: str) -> str:
        tags = ", ".join(item.tags)
        date = datetime.now(timezone.utc).date().isoformat()
        return (
            "---\n"
            f'title: "{item.title}"\n'
            f'date: "{date}"\n'
            f"tags: [{tags}]\n"
            'source: "pensive_ai_pipeline"\n'
            "---\n\n"
            f"{markdown}"
        )

    def publish(self, item: QueueManifest, markdown: str, overwrite: bool = False) -> PublishResult:
        output_path = self._output_dir / f"{item.slug}.md"
        rendered = self._with_frontmatter(item, markdown)
        if output_path.exists():
            existing = read_text(output_path)
            if existing == rendered:
                return PublishResult(id=item.id, status="published", output_path=str(output_path), skipped=True)
            if not overwrite:
                raise FileExistsError(f"Published file exists with different content: {output_path}")
        write_text(output_path, rendered)
        return PublishResult(
            id=item.id,
            status="published",
            output_path=str(output_path),
            skipped=False,
        )
