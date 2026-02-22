from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path

from pensive_ai_pipeline.config import Settings, validate_for_drafting, validate_for_transcription
from pensive_ai_pipeline.llm.ollama_client import OllamaClient
from pensive_ai_pipeline.llm.prompts import (
    build_draft_messages,
    build_placeholder_retry_messages,
    build_section_repair_messages,
)
from pensive_ai_pipeline.publishing.publish_stub import create_publish_artifact
from pensive_ai_pipeline.transcription.whisper_api import WhisperAPIClient
from pensive_ai_pipeline.utils.files import read_json, read_text, write_json, write_text
from pensive_ai_pipeline.utils.text import (
    contains_placeholders,
    detect_generic_phrases,
    derive_title,
    ensure_required_sections,
    iso_utc_now,
    slugify,
)
from pensive_ai_pipeline.voice_alignment.similarity import (
    CorpusDocument,
    make_excerpt,
    rank_similar_documents,
)

logger = logging.getLogger(__name__)

ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a"}
CORPUS_EXTENSIONS = {".md", ".txt"}


def _transcripts_dir(settings: Settings) -> Path:
    return settings.data_dir / "transcripts"


def _drafts_dir(settings: Settings) -> Path:
    return settings.data_dir / "drafts"


def _publish_queue_dir(settings: Settings) -> Path:
    return settings.data_dir / "publish_queue"


def build_transcript_paths(audio_path: Path, transcript_id: str, settings: Settings) -> tuple[Path, Path]:
    base = f"{slugify(audio_path.stem)}_{transcript_id}"
    return (_transcripts_dir(settings) / f"{base}.json", _transcripts_dir(settings) / f"{base}.txt")


def build_draft_paths(transcript_id: str, draft_id: str, settings: Settings) -> tuple[Path, Path]:
    base = f"draft_{transcript_id}_{draft_id}"
    return (_drafts_dir(settings) / f"{base}.md", _drafts_dir(settings) / f"{base}.json")


def _validate_audio_input(audio_path: Path) -> None:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not audio_path.is_file():
        raise ValueError(f"Audio path is not a file: {audio_path}")
    if audio_path.suffix.lower() not in ALLOWED_AUDIO_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise ValueError(f"Unsupported audio extension '{audio_path.suffix}'. Allowed: {allowed}")


def _iter_corpus_files(settings: Settings) -> list[Path]:
    corpus_dir = settings.corpus_dir
    if not corpus_dir.exists():
        return []
    files = [path for path in sorted(corpus_dir.iterdir()) if path.is_file() and path.suffix.lower() in CORPUS_EXTENSIONS]
    return files[: settings.corpus_max_docs]


def get_corpus_diagnostics(settings: Settings) -> dict[str, object]:
    files = _iter_corpus_files(settings)
    total_size = sum(path.stat().st_size for path in files)
    warning: str | None = None
    if len(files) < 5:
        warning = "Fewer than 5 corpus posts found. Voice matching quality may be weak."
    elif total_size > 8 * 1024 * 1024:
        warning = "Corpus size is large (>8MB). Prompt size and selection latency may increase."
    return {
        "count": len(files),
        "filenames": [path.name for path in files],
        "total_size_bytes": total_size,
        "warning": warning,
    }


def _load_corpus_documents(settings: Settings) -> list[CorpusDocument]:
    docs: list[CorpusDocument] = []
    for path in _iter_corpus_files(settings):
        try:
            text = read_text(path).strip()
        except OSError:
            continue
        if text:
            docs.append(CorpusDocument(filename=path.name, text=text))
    return docs


def select_style_anchors(transcript_text: str, settings: Settings) -> tuple[list[dict[str, str]], dict[str, float]]:
    docs = _load_corpus_documents(settings)
    if not docs:
        return [], {}

    ranked = rank_similar_documents(transcript_text, docs, top_k=settings.corpus_top_k)
    doc_lookup = {doc.filename: doc for doc in docs}
    anchors: list[dict[str, str]] = []
    scores: dict[str, float] = {}
    for item in ranked:
        doc = doc_lookup.get(item.filename)
        if not doc:
            continue
        anchors.append(
            {
                "filename": doc.filename,
                "excerpt": make_excerpt(doc.text, settings.corpus_excerpt_chars),
            }
        )
        scores[doc.filename] = round(item.score, 6)
    return anchors, scores


def transcribe_audio(audio_path: Path, settings: Settings) -> Path:
    validate_for_transcription(settings)
    _validate_audio_input(audio_path)
    logger.info("Starting transcription for %s", audio_path)

    client = WhisperAPIClient(
        api_key=settings.openai_api_key,
        model=settings.openai_whisper_model,
    )
    transcript_text = client.transcribe_file(audio_path)
    transcript_id = str(uuid.uuid4())
    created_at = iso_utc_now()
    transcript_json_path, transcript_txt_path = build_transcript_paths(audio_path, transcript_id, settings)

    payload = {
        "id": transcript_id,
        "source_audio": str(audio_path),
        "created_at": created_at,
        "text": transcript_text,
        "model": settings.openai_whisper_model,
    }
    write_json(transcript_json_path, payload)
    write_text(transcript_txt_path, transcript_text)
    logger.info("Transcript files saved: %s and %s", transcript_json_path, transcript_txt_path)
    return transcript_json_path


def _read_transcript_payload(transcript_path: Path) -> dict[str, str]:
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transcript file not found: {transcript_path}")

    if transcript_path.suffix.lower() == ".json":
        payload = read_json(transcript_path)
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError(f"Transcript JSON missing 'text': {transcript_path}")
        transcript_id = str(payload.get("id") or uuid.uuid4())
        return {"id": transcript_id, "text": text}

    text = read_text(transcript_path).strip()
    if not text:
        raise ValueError(f"Transcript file is empty: {transcript_path}")
    return {"id": slugify(transcript_path.stem), "text": text}


def _extract_section(markdown: str, heading: str) -> str:
    pattern = rf"(?is)^##\s*{re.escape(heading)}\s*$\n(.*?)(?=^##\s+|\Z)"
    match = re.search(pattern, markdown, flags=re.MULTILINE)
    if not match:
        return ""
    return match.group(1).strip()


def _normalize_markdown_output(raw_response: str) -> str:
    cleaned = raw_response.strip()
    if not cleaned:
        return ""
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return cleaned

    if not isinstance(parsed, dict):
        return cleaned
    body = str(parsed.get("body_markdown", "")).strip()
    title = str(parsed.get("chosen_title", "")).strip() or "Untitled Draft"
    tldr_items = parsed.get("tldr", [])
    tags = parsed.get("tags", [])
    auth = str(parsed.get("authenticity_check", "")).strip() or "No assumptions made."
    tldr = [str(item).strip() for item in tldr_items if str(item).strip()][:5] if isinstance(tldr_items, list) else []
    tag_values = [slugify(str(tag)) for tag in tags if str(tag).strip()][:10] if isinstance(tags, list) else []

    tldr_block = "\n".join(f"- {line}" for line in tldr) or "- Key point one.\n- Key point two.\n- Key point three."
    tags_line = ", ".join(tag_values) or "draft, notes, writing"
    key_takeaways = "- Key takeaway one.\n- Key takeaway two.\n- Key takeaway three."
    final_body = body or "This draft was generated from the transcript and should be refined before publishing."
    return (
        f"# {title}\n\n"
        "## TL;DR\n"
        f"{tldr_block}\n\n"
        "## Body\n"
        f"{final_body}\n\n"
        "## Key Takeaways\n"
        f"{key_takeaways}\n\n"
        "## Final Thoughts\n"
        "The review lands with a clear recommendation grounded in the transcript details.\n\n"
        "## Tags\n"
        f"{tags_line}\n\n"
        "## Authenticity Check\n"
        f"{auth}\n"
    )


def _extract_metadata_from_markdown(markdown: str) -> dict[str, object]:
    chosen_title = derive_title(markdown).lstrip("# ").strip() or "Untitled Draft"
    tags_section = _extract_section(markdown, "Tags")
    tags = [slugify(part) for part in re.split(r"[,\n]", tags_section) if part.strip()]
    tags = tags[:10] if tags else ["draft", "notes", "writing", "reflection", "blog"]
    title_options = [chosen_title, f"{chosen_title} (Alt 1)", f"{chosen_title} (Alt 2)"]
    return {
        "chosen_title": chosen_title,
        "title_options": title_options,
        "tags": tags,
    }


def generate_draft(transcript_path: Path, settings: Settings) -> Path:
    validate_for_drafting(settings)
    transcript_payload = _read_transcript_payload(transcript_path)
    transcript_id = transcript_payload["id"]
    transcript_text = transcript_payload["text"]
    logger.info("Generating draft from transcript %s", transcript_path)

    style_anchors, similarity_scores = select_style_anchors(transcript_text, settings)
    if style_anchors:
        logger.info("Selected style anchors: %s", ", ".join(anchor["filename"] for anchor in style_anchors))
    else:
        logger.info("No style anchors found in corpus; proceeding without anchors.")

    client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
    )
    messages = build_draft_messages(
        transcript_text,
        style_anchors=style_anchors,
        draft_style=settings.draft_style,
        voice_tone=settings.voice_tone,
    )
    raw_response = client.chat(messages)
    markdown = _normalize_markdown_output(raw_response)

    if contains_placeholders(markdown):
        logger.warning("Placeholder-like text detected in draft. Retrying once with stricter prompt.")
        retry_messages = build_placeholder_retry_messages(
            transcript_text=transcript_text,
            style_anchors=style_anchors,
            previous_output=markdown,
            draft_style=settings.draft_style,
            voice_tone=settings.voice_tone,
        )
        retry_response = client.chat(retry_messages)
        markdown = _normalize_markdown_output(retry_response)
        if contains_placeholders(markdown):
            logger.warning(
                "Draft still contains placeholder-like text after retry. Saving output for manual review."
            )

    markdown, section_warnings = ensure_required_sections(markdown)
    if section_warnings:
        logger.warning("Draft section validation warnings: %s", "; ".join(section_warnings))
        repair_messages = build_section_repair_messages(
            transcript_text=transcript_text,
            style_anchors=style_anchors,
            previous_output=markdown,
            warnings=section_warnings,
            draft_style=settings.draft_style,
            voice_tone=settings.voice_tone,
        )
        repaired = client.chat(repair_messages)
        markdown = _normalize_markdown_output(repaired)
        markdown, final_warnings = ensure_required_sections(markdown)
        if final_warnings:
            logger.warning(
                "Section repair pass completed but warnings remain: %s",
                "; ".join(final_warnings),
            )

    generic_hits = detect_generic_phrases(markdown)
    if generic_hits:
        logger.warning(
            "Generic review phrases detected: %s. Consider revising for more specificity.",
            ", ".join(generic_hits),
        )

    extracted = _extract_metadata_from_markdown(markdown)

    draft_id = str(uuid.uuid4())
    created_at = iso_utc_now()
    draft_md_path, draft_json_path = build_draft_paths(transcript_id, draft_id, settings)
    write_text(draft_md_path, markdown)
    write_json(
        draft_json_path,
        {
            "id": draft_id,
            "transcript_id": transcript_id,
            "created_at": created_at,
            "ollama_model": settings.ollama_model,
            "title_options": extracted["title_options"],
            "chosen_title": extracted["chosen_title"],
            "tags": extracted["tags"],
            "markdown_path": str(draft_md_path),
            "style_anchors": [anchor["filename"] for anchor in style_anchors],
            "similarity_scores": similarity_scores,
        },
    )
    logger.info("Draft markdown saved to %s", draft_md_path)
    return draft_md_path


def run_pipeline(audio_path: Path, settings: Settings) -> tuple[Path, Path]:
    transcript_json_path = transcribe_audio(audio_path, settings)
    draft_markdown_path = generate_draft(transcript_json_path, settings)
    return transcript_json_path, draft_markdown_path


def get_draft_preview_lines(draft_path: Path, max_lines: int = 30) -> list[str]:
    content = read_text(draft_path)
    lines = content.splitlines()
    return lines[:max_lines]


def _load_draft_metadata(markdown_path: Path) -> tuple[str, str]:
    metadata_path = markdown_path.with_suffix(".json")
    if metadata_path.exists():
        payload = read_json(metadata_path)
        draft_id = str(payload.get("id", "")).strip() or slugify(markdown_path.stem)
        chosen_title = str(payload.get("chosen_title", "")).strip() or derive_title(read_text(markdown_path))
        return draft_id, chosen_title
    return slugify(markdown_path.stem), derive_title(read_text(markdown_path))


def publish_draft(markdown_path: Path, settings: Settings, approved: bool) -> Path:
    if not markdown_path.exists():
        raise FileNotFoundError(f"Draft file not found: {markdown_path}")
    if not markdown_path.is_file():
        raise ValueError(f"Draft path is not a file: {markdown_path}")

    draft_id, chosen_title = _load_draft_metadata(markdown_path)
    approved_at = iso_utc_now()
    status = "approved" if approved else "rejected"
    artifact_path = create_publish_artifact(
        queue_dir=_publish_queue_dir(settings),
        draft_id=draft_id,
        markdown_path=markdown_path,
        chosen_title=chosen_title,
        approved_at=approved_at,
        status=status,
    )
    logger.info("Publish artifact created: %s", artifact_path)
    return artifact_path
