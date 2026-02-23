from __future__ import annotations

from pathlib import Path
from typing import Any

from pensive_ai_pipeline.publish.models import PublishResult, QueueManifest
from pensive_ai_pipeline.publish.publisher import Publisher
from pensive_ai_pipeline.utils.files import ensure_dir, write_text


class BloggerPublisherError(RuntimeError):
    """Raised when Blogger publishing fails."""


class BloggerPublisher(Publisher):
    SCOPE = "https://www.googleapis.com/auth/blogger"

    def __init__(
        self,
        blog_id: str,
        client_secrets_path: Path,
        token_path: Path,
        service: Any | None = None,
    ) -> None:
        if not blog_id:
            raise BloggerPublisherError("BLOGGER_BLOG_ID is required for Blogger publishing.")
        self._blog_id = blog_id
        self._client_secrets_path = client_secrets_path
        self._token_path = token_path
        self._service = service

    def _build_service(self) -> Any:
        if self._service is not None:
            return self._service
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build
        except ModuleNotFoundError as exc:  # pragma: no cover - runtime dependency guard
            raise BloggerPublisherError(
                "Google client libraries are missing. Install requirements.txt dependencies."
            ) from exc

        creds = None
        ensure_dir(self._token_path.parent)
        if self._token_path.exists():
            creds = Credentials.from_authorized_user_file(str(self._token_path), [self.SCOPE])
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not self._client_secrets_path.exists():
                    raise BloggerPublisherError(
                        f"Blogger client secrets file not found: {self._client_secrets_path}"
                    )
                flow = InstalledAppFlow.from_client_secrets_file(str(self._client_secrets_path), [self.SCOPE])
                creds = flow.run_local_server(port=0)
            self._token_path.write_text(creds.to_json(), encoding="utf-8")
        self._service = build("blogger", "v3", credentials=creds)
        return self._service

    def _markdown_to_html(self, markdown_text: str) -> str:
        try:
            import markdown as md
        except ModuleNotFoundError as exc:  # pragma: no cover - runtime dependency guard
            raise BloggerPublisherError(
                "markdown package is missing. Install requirements.txt dependencies."
            ) from exc
        return md.markdown(markdown_text)

    def _render_html(self, item: QueueManifest, markdown_text: str) -> str:
        html = self._markdown_to_html(markdown_text)
        if item.image_url:
            alt = item.image_alt or item.title
            image_html = f'<p><img src="{item.image_url}" alt="{alt}"/></p>'
            return f"{image_html}\n{html}"
        return html

    def publish(self, item: QueueManifest, markdown: str, overwrite: bool = False) -> PublishResult:
        service = self._build_service()
        rendered_html = self._render_html(item, markdown)
        payload: dict[str, Any] = {
            "title": item.title,
            "content": rendered_html,
            "labels": item.tags,
        }

        try:
            posts = service.posts()
            if item.blogger_post_id:
                update_response = posts.update(
                    blogId=self._blog_id,
                    postId=item.blogger_post_id,
                    body=payload,
                ).execute()
                post_id = str(update_response.get("id", item.blogger_post_id))
                publish_response = posts.publish(blogId=self._blog_id, postId=post_id).execute()
            else:
                insert_response = posts.insert(
                    blogId=self._blog_id,
                    isDraft=True,
                    body=payload,
                ).execute()
                post_id = str(insert_response.get("id", ""))
                if not post_id:
                    raise BloggerPublisherError("Blogger API did not return a post id.")
                publish_response = posts.publish(blogId=self._blog_id, postId=post_id).execute()
        except Exception as exc:  # noqa: BLE001
            raise BloggerPublisherError(f"Blogger publish failed: {exc}") from exc

        post_url = str(publish_response.get("url", ""))
        output_path = f"blogger:{post_id}"
        return PublishResult(
            id=item.id,
            status="published",
            output_path=output_path,
            skipped=False,
            external_post_id=post_id,
            external_post_url=post_url,
        )

    def render_html_to_path(self, item: QueueManifest, markdown_text: str, output_path: Path) -> Path:
        html = self._render_html(item, markdown_text)
        write_text(output_path, html)
        return output_path
