from __future__ import annotations

from pathlib import Path

from pensive_ai_pipeline.config import Settings
from pensive_ai_pipeline.publish.blogger_publisher import BloggerPublisher
from pensive_ai_pipeline.publish.models import PublishResult, QueueManifest
from pensive_ai_pipeline.publish.workflow import (
    approve_draft,
    list_queue_items,
    publish_all,
    publish_queue_item,
)
from pensive_ai_pipeline.utils.files import read_json, write_json, write_text
from pensive_ai_pipeline.utils.text import iso_utc_now


def _settings(base: Path) -> Settings:
    return Settings(
        openai_api_key="key",
        openai_whisper_model="whisper-1",
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.1:8b",
        log_level="INFO",
        data_dir=base / "data",
        corpus_dir=base / "data" / "corpus_posts",
        corpus_top_k=3,
        corpus_max_docs=50,
        corpus_excerpt_chars=1000,
        draft_style="book_review",
        voice_tone="balanced",
        embeddings_provider="openai",
        openai_embedding_model="text-embedding-3-small",
        vectorstore_backend="sqlite",
        vectorstore_path=base / "data" / "vectorstore" / "pensive_vectors.sqlite",
        retrieval_method="tfidf",
        embeddings_batch_size=16,
        embeddings_max_chars_per_doc=20000,
        auto_reindex_corpus=True,
        auto_reindex_mode="auto",
        auto_reindex_max_files=500,
        corpus_stale_check="hash",
        retrieval_log_level="summary",
        auto_rewrite_enabled=False,
        publish_target="file",
        blogger_blog_id="test-blog",
        blogger_client_secrets="tests/client_secret.json",
        blogger_token_path=base / "data" / "blogger" / "token.json",
    )


def _draft_md(title: str) -> str:
    return (
        f"# {title}\n\n"
        "## TL;DR\n- One\n- Two\n- Three\n\n"
        "## Body\nBody paragraph.\n\n"
        "## Key Takeaways\n- A\n- B\n- C\n\n"
        "## Final Thoughts\nFinal note.\n\n"
        "## Tags\nbook,review,notes\n\n"
        "## Authenticity Check\nNo assumptions made.\n"
    )


def _create_draft(settings: Settings, draft_id: str, title: str) -> Path:
    drafts_dir = settings.data_dir / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    md_path = drafts_dir / f"draft_t_{draft_id}.md"
    json_path = md_path.with_suffix(".json")
    write_text(md_path, _draft_md(title))
    write_json(
        json_path,
        {
            "id": draft_id,
            "created_at": iso_utc_now(),
            "draft_path": str(md_path),
            "markdown_path": str(md_path),
            "audio_path": "data/raw_audio/source.m4a",
            "transcript_paths": {"json": "data/transcripts/t.json"},
            "style_profile_path": "data/style_profiles/style_1.json",
            "status": "draft",
        },
    )
    return md_path


def test_approving_creates_manifest_and_is_idempotent(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    draft = _create_draft(settings, "one", "First Draft")

    manifest_path = approve_draft(settings, draft_path=draft)
    assert manifest_path.exists()
    payload = read_json(manifest_path)
    assert payload["status"] == "queued"
    assert payload["slug"] == "first-draft"
    assert payload["checksum_sha256"]

    manifest_path_2 = approve_draft(settings, draft_path=draft)
    assert manifest_path_2 == manifest_path
    assert len(list_queue_items(settings)) == 1


def test_approve_with_image_url_persists_manifest_fields(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    draft = _create_draft(settings, "img", "Image Draft")
    manifest_path = approve_draft(
        settings,
        draft_path=draft,
        image_url="https://example.com/cover.jpg",
        image_alt="Cover art",
    )
    payload = read_json(manifest_path)
    assert payload["image_url"] == "https://example.com/cover.jpg"
    assert payload["image_alt"] == "Cover art"


def test_publishing_creates_file_and_updates_manifest(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    draft = _create_draft(settings, "two", "Publish Me")
    queue_path = approve_draft(settings, draft_path=draft)
    queue_id = read_json(queue_path)["id"]

    output = publish_queue_item(settings, queue_id=queue_id)
    assert output.exists()
    content = output.read_text(encoding="utf-8")
    assert content.startswith("---\n")
    assert 'title: "Publish Me"' in content
    assert "## Body" in content

    updated = read_json(queue_path)
    assert updated["status"] == "published"
    assert updated["published_path"] == str(output)


def test_publish_is_idempotent_when_run_twice(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    draft = _create_draft(settings, "three", "Same Output")
    queue_path = approve_draft(settings, draft_path=draft)
    queue_id = read_json(queue_path)["id"]

    first = publish_queue_item(settings, queue_id=queue_id)
    second = publish_queue_item(settings, queue_id=queue_id)
    assert first == second


def test_checksum_mismatch_blocks_publish_unless_force(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    draft = _create_draft(settings, "four", "Edited Later")
    queue_path = approve_draft(settings, draft_path=draft)
    queue_id = read_json(queue_path)["id"]

    write_text(draft, _draft_md("Edited Later Updated"))
    try:
        publish_queue_item(settings, queue_id=queue_id)
        assert False, "Expected checksum mismatch to block publish"
    except ValueError as exc:
        assert "Draft changed since approval" in str(exc)

    output = publish_queue_item(settings, queue_id=queue_id, force=True, overwrite=True)
    assert output.exists()


def test_publish_all_publishes_in_created_order(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    draft_a = _create_draft(settings, "a", "First")
    draft_b = _create_draft(settings, "b", "Second")

    queue_a = approve_draft(settings, draft_path=draft_a)
    queue_b = approve_draft(settings, draft_path=draft_b)
    payload_a = read_json(queue_a)
    payload_b = read_json(queue_b)
    payload_a["created_at"] = "2026-01-01T00:00:00+00:00"
    payload_b["created_at"] = "2026-01-02T00:00:00+00:00"
    write_json(queue_a, payload_a)
    write_json(queue_b, payload_b)

    outputs, failures = publish_all(settings)
    assert failures == []
    assert len(outputs) == 2
    assert outputs[0].name == "first.md"
    assert outputs[1].name == "second.md"


def test_publish_target_blogger_calls_mocked_publisher(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    draft = _create_draft(settings, "bg1", "Blogger Draft")
    queue_path = approve_draft(settings, draft_path=draft)
    queue_id = read_json(queue_path)["id"]

    calls: list[str] = []

    class FakeBloggerPublisher:
        def __init__(self, blog_id, client_secrets_path, token_path, service=None):  # type: ignore[no-untyped-def]
            _ = (blog_id, client_secrets_path, token_path, service)

        def publish(self, item, markdown, overwrite=False):  # type: ignore[no-untyped-def]
            _ = (item, markdown, overwrite)
            calls.append("publish")
            return PublishResult(
                id=queue_id,
                status="published",
                output_path=f"blogger:{queue_id}",
                external_post_id="post-123",
                external_post_url="https://blogger.example/post-123",
            )

    monkeypatch.setattr("pensive_ai_pipeline.publish.workflow.BloggerPublisher", FakeBloggerPublisher)
    output = publish_queue_item(settings, queue_id=queue_id, target="blogger")
    assert str(output) == f"blogger:{queue_id}"
    assert calls == ["publish"]
    payload = read_json(queue_path)
    assert payload["blogger_post_id"] == "post-123"
    assert payload["blogger_post_url"] == "https://blogger.example/post-123"


def test_blogger_publish_idempotent_skips_second_call(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    draft = _create_draft(settings, "bg2", "Blogger Idempotent")
    queue_path = approve_draft(settings, draft_path=draft)
    queue_id = read_json(queue_path)["id"]
    call_count = {"count": 0}

    class FakeBloggerPublisher:
        def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            _ = (args, kwargs)

        def publish(self, item, markdown, overwrite=False):  # type: ignore[no-untyped-def]
            _ = (item, markdown, overwrite)
            call_count["count"] += 1
            return PublishResult(
                id=queue_id,
                status="published",
                output_path=f"blogger:{queue_id}",
                external_post_id="post-abc",
            )

    monkeypatch.setattr("pensive_ai_pipeline.publish.workflow.BloggerPublisher", FakeBloggerPublisher)
    publish_queue_item(settings, queue_id=queue_id, target="blogger")
    publish_queue_item(settings, queue_id=queue_id, target="blogger")
    assert call_count["count"] == 1


def test_blogger_checksum_mismatch_blocks_without_force(monkeypatch, tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    draft = _create_draft(settings, "bg3", "Blogger Checksum")
    queue_path = approve_draft(settings, draft_path=draft)
    queue_id = read_json(queue_path)["id"]

    class FakeBloggerPublisher:
        def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            _ = (args, kwargs)

        def publish(self, item, markdown, overwrite=False):  # type: ignore[no-untyped-def]
            _ = (item, markdown, overwrite)
            return PublishResult(id=queue_id, status="published", output_path=f"blogger:{queue_id}")

    monkeypatch.setattr("pensive_ai_pipeline.publish.workflow.BloggerPublisher", FakeBloggerPublisher)
    publish_queue_item(settings, queue_id=queue_id, target="blogger")
    write_text(draft, _draft_md("Blogger Checksum Updated"))

    try:
        publish_queue_item(settings, queue_id=queue_id, target="blogger")
        assert False, "Expected checksum mismatch to block publish"
    except ValueError as exc:
        assert "Draft changed since approval" in str(exc)

    publish_queue_item(settings, queue_id=queue_id, target="blogger", force=True)


def test_blogger_publisher_create_and_update_with_mocked_service(tmp_path: Path) -> None:
    class FakeRequest:
        def __init__(self, payload):
            self._payload = payload

        def execute(self):
            return self._payload

    class FakePostsAPI:
        def __init__(self):
            self.calls: list[str] = []

        def insert(self, **kwargs):  # type: ignore[no-untyped-def]
            self.calls.append("insert")
            return FakeRequest({"id": "inserted-1"})

        def publish(self, **kwargs):  # type: ignore[no-untyped-def]
            self.calls.append("publish")
            post_id = kwargs.get("postId", "inserted-1")
            return FakeRequest({"id": post_id, "url": f"https://blogger.example/{post_id}"})

        def update(self, **kwargs):  # type: ignore[no-untyped-def]
            self.calls.append("update")
            return FakeRequest({"id": kwargs.get("postId", "updated-1")})

    class FakeService:
        def __init__(self):
            self.posts_api = FakePostsAPI()

        def posts(self):
            return self.posts_api

    service = FakeService()
    publisher = BloggerPublisher(
        blog_id="blog-id",
        client_secrets_path=tmp_path / "client_secret.json",
        token_path=tmp_path / "token.json",
        service=service,
    )

    manifest = QueueManifest(
        id="id-1",
        created_at=iso_utc_now(),
        draft_path="draft.md",
        source_audio_path="",
        transcript_path="",
        style_profile_path="",
        title="My Title",
        slug="my-title",
        tags=["a", "b"],
        status="queued",
        published_path="",
        checksum_sha256="abc",
    )
    result_create = publisher.publish(manifest, "# Title\n\nBody")
    assert result_create.external_post_id == "inserted-1"
    assert "insert" in service.posts_api.calls
    assert "publish" in service.posts_api.calls

    service.posts_api.calls.clear()
    manifest.blogger_post_id = "existing-9"
    result_update = publisher.publish(manifest, "# Title\n\nBody")
    assert result_update.external_post_id == "existing-9"
    assert service.posts_api.calls == ["update", "publish"]
