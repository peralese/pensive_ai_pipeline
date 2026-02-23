from __future__ import annotations

import json
import logging
import re
import uuid
import hashlib
from dataclasses import dataclass
from pathlib import Path

from pensive_ai_pipeline.config import Settings, validate_for_drafting, validate_for_transcription
from pensive_ai_pipeline.llm.ollama_client import OllamaClient
from pensive_ai_pipeline.llm.prompts import (
    build_draft_messages,
    build_placeholder_retry_messages,
    build_section_repair_messages,
    build_style_polish_messages,
    build_style_profile_messages,
)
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
from pensive_ai_pipeline.vectorstore.embeddings import OpenAIEmbeddingsClient, EmbeddingsError
from pensive_ai_pipeline.vectorstore.indexer import index_corpus, is_index_stale
from pensive_ai_pipeline.vectorstore.logging_utils import log_retrieval_summary
from pensive_ai_pipeline.vectorstore.retrieval import retrieve_top_k
from pensive_ai_pipeline.vectorstore.store import SQLiteVectorStore
from pensive_ai_pipeline.style.profile import StyleProfile
from pensive_ai_pipeline.style.evaluation import evaluate_draft
from pensive_ai_pipeline.style.rewrite import rewrite_sections
from pensive_ai_pipeline.style.scoring import score_voice_match
from pensive_ai_pipeline.style.synthesizer import AnchorDoc, default_style_profile, synthesize_style_profile

logger = logging.getLogger(__name__)

ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a"}
CORPUS_EXTENSIONS = {".md", ".txt"}


@dataclass(slots=True)
class RetrievalSelection:
    method: str
    anchors: list[dict[str, str]]
    scores: dict[str, float]
    ranked: list[tuple[str, float]]
    reason: str | None = None
    debug_context: dict[str, object] | None = None


def _transcripts_dir(settings: Settings) -> Path:
    return settings.data_dir / "transcripts"


def _drafts_dir(settings: Settings) -> Path:
    return settings.data_dir / "drafts"


def _style_profiles_dir(settings: Settings) -> Path:
    return settings.data_dir / "style_profiles"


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
    vectorstore_info: dict[str, object] = {
        "path": str(settings.vectorstore_path),
        "indexed_docs": 0,
        "missing": False,
        "stale": False,
    }
    if settings.retrieval_method == "embeddings":
        store = SQLiteVectorStore(settings.vectorstore_path)
        vectorstore_info["indexed_docs"] = store.count()
        vectorstore_info["missing"] = store.count() == 0
        stale, diff = is_index_stale(store, settings)
        vectorstore_info["stale"] = stale
        vectorstore_info["diff"] = {
            "added": len(diff.added),
            "removed": len(diff.removed),
            "modified": len(diff.modified),
        }
        if store.count() == 0:
            warning = "Embeddings retrieval enabled but index is missing. Run index-corpus."
        elif stale:
            warning = "Embeddings index appears stale for current corpus. Re-run index-corpus."
    return {
        "count": len(files),
        "filenames": [path.name for path in files],
        "total_size_bytes": total_size,
        "warning": warning,
        "vectorstore": vectorstore_info,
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


def _select_style_anchors_tfidf(
    transcript_text: str,
    settings: Settings,
    reason: str | None = None,
    debug_context: dict[str, object] | None = None,
) -> RetrievalSelection:
    docs = _load_corpus_documents(settings)
    if not docs:
        return RetrievalSelection(
            method="tfidf",
            anchors=[],
            scores={},
            ranked=[],
            reason=reason,
            debug_context=debug_context,
        )

    ranked = rank_similar_documents(transcript_text, docs, top_k=settings.corpus_top_k)
    doc_lookup = {doc.filename: doc for doc in docs}
    anchors: list[dict[str, str]] = []
    scores: dict[str, float] = {}
    ranking: list[tuple[str, float]] = []
    for item in ranked:
        doc = doc_lookup.get(item.filename)
        if not doc:
            continue
        ranking.append((item.filename, round(item.score, 6)))
        anchors.append(
            {
                "filename": doc.filename,
                "excerpt": make_excerpt(doc.text, settings.corpus_excerpt_chars),
            }
        )
        scores[doc.filename] = round(item.score, 6)
    return RetrievalSelection(
        method="tfidf",
        anchors=anchors,
        scores=scores,
        ranked=ranking,
        reason=reason,
        debug_context=debug_context,
    )


def _select_style_anchors_embeddings(
    transcript_text: str,
    settings: Settings,
) -> RetrievalSelection:
    def _diff_summary(added: list[str], removed: list[str], modified: list[str]) -> str:
        summary = f"Corpus changed: +{len(added)} added, -{len(removed)} removed, {len(modified)} modified"
        names = added + removed + modified
        if 0 < len(names) <= 10:
            summary += f" ({', '.join(names)})"
        return summary

    debug_context: dict[str, object] = {}
    try:
        store = SQLiteVectorStore(settings.vectorstore_path)
        debug_context["indexed_docs"] = store.count()
        stale, diff = is_index_stale(store, settings)
        debug_context["stale_added"] = len(diff.added)
        debug_context["stale_removed"] = len(diff.removed)
        debug_context["stale_modified"] = len(diff.modified)
        if stale:
            summary = _diff_summary(diff.added, diff.removed, diff.modified)
            logger.info(
                "Corpus index stale detected (added=%s, removed=%s, modified=%s).",
                len(diff.added),
                len(diff.removed),
                len(diff.modified),
            )
            effective_mode = settings.auto_reindex_mode if settings.auto_reindex_corpus else "warn"
            if effective_mode == "auto":
                logger.info("Auto reindexing corpus embeddings...")
                stats = index_corpus(settings=settings, force=False, store=store)
                logger.info(
                    "Auto reindex complete: scanned=%s, indexed=%s, skipped=%s, removed=%s",
                    stats.total_docs,
                    stats.indexed,
                    stats.skipped_unchanged,
                    stats.removed,
                )
                debug_context["indexed_docs"] = store.count()
            elif effective_mode == "warn":
                logger.warning("%s. Corpus changed but AUTO_REINDEX_MODE=warn; index not rebuilt.", summary)
            else:
                raise RuntimeError(summary)
        else:
            logger.debug("Corpus index up-to-date.")

        if store.count() == 0:
            return _select_style_anchors_tfidf(
                transcript_text,
                settings,
                reason="index_missing",
                debug_context=debug_context,
            )

        embedder = OpenAIEmbeddingsClient(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
            batch_size=settings.embeddings_batch_size,
            max_chars_per_doc=settings.embeddings_max_chars_per_doc,
        )
        debug_context["embedding_model"] = settings.openai_embedding_model
        results = retrieve_top_k(
            query_text=transcript_text,
            k=settings.corpus_top_k,
            embedder=embedder,
            store=store,
        )
        if not results:
            return _select_style_anchors_tfidf(
                transcript_text,
                settings,
                reason="no_results",
                debug_context=debug_context,
            )
    except EmbeddingsError as exc:
        logger.warning("Embeddings retrieval unavailable: %s. Falling back to tfidf.", exc)
        return _select_style_anchors_tfidf(
            transcript_text,
            settings,
            reason="embeddings_error",
            debug_context=debug_context,
        )
    except Exception as exc:
        if isinstance(exc, RuntimeError):
            raise
        logger.warning("Embeddings retrieval failed: %s. Falling back to tfidf.", exc)
        return _select_style_anchors_tfidf(
            transcript_text,
            settings,
            reason="retrieval_failure",
            debug_context=debug_context,
        )

    anchors: list[dict[str, str]] = []
    scores: dict[str, float] = {}
    ranking: list[tuple[str, float]] = []
    for item in results:
        path = Path(item.path)
        if not path.exists():
            continue
        try:
            content = read_text(path)
        except OSError:
            continue
        ranking.append((item.filename, round(item.score, 6)))
        anchors.append(
            {
                "filename": item.filename,
                "excerpt": make_excerpt(content, settings.corpus_excerpt_chars),
            }
        )
        scores[item.filename] = round(item.score, 6)
    if not anchors:
        return _select_style_anchors_tfidf(
            transcript_text,
            settings,
            reason="no_results",
            debug_context=debug_context,
        )
    return RetrievalSelection(
        method="embeddings",
        anchors=anchors,
        scores=scores,
        ranked=ranking,
        reason=None,
        debug_context=debug_context,
    )


def select_style_anchors(transcript_text: str, settings: Settings) -> RetrievalSelection:
    if settings.retrieval_method == "embeddings":
        return _select_style_anchors_embeddings(transcript_text, settings)
    return _select_style_anchors_tfidf(transcript_text, settings)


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
        "transcript_json_path": str(transcript_json_path),
        "transcript_txt_path": str(transcript_txt_path),
    }
    write_json(transcript_json_path, payload)
    write_text(transcript_txt_path, transcript_text)
    logger.info("Transcript files saved: %s and %s", transcript_json_path, transcript_txt_path)
    return transcript_json_path


def _read_transcript_payload(transcript_path: Path) -> dict[str, object]:
    if not transcript_path.exists():
        raise FileNotFoundError(f"Transcript file not found: {transcript_path}")

    if transcript_path.suffix.lower() == ".json":
        payload = read_json(transcript_path)
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError(f"Transcript JSON missing 'text': {transcript_path}")
        transcript_id = str(payload.get("id") or uuid.uuid4())
        txt_path = payload.get("transcript_txt_path")
        if not txt_path:
            txt_path = str(transcript_path.with_suffix(".txt"))
        return {
            "id": transcript_id,
            "text": text,
            "audio_path": str(payload.get("source_audio", "")),
            "transcript_json_path": str(transcript_path),
            "transcript_txt_path": str(txt_path),
        }

    text = read_text(transcript_path).strip()
    if not text:
        raise ValueError(f"Transcript file is empty: {transcript_path}")
    return {
        "id": slugify(transcript_path.stem),
        "text": text,
        "audio_path": "",
        "transcript_json_path": str(transcript_path) if transcript_path.suffix.lower() == ".json" else "",
        "transcript_txt_path": str(transcript_path),
    }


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


def _load_anchor_docs(style_anchors: list[dict[str, str]], settings: Settings) -> list[AnchorDoc]:
    docs: list[AnchorDoc] = []
    for anchor in style_anchors:
        filename = anchor.get("filename", "")
        if not filename:
            continue
        path = settings.corpus_dir / filename
        if not path.exists():
            continue
        docs.append(AnchorDoc(filename=filename, content=read_text(path)))
    return docs


def _style_cache_name(style_anchors: list[dict[str, str]]) -> str:
    joined = "|".join(sorted(anchor.get("filename", "") for anchor in style_anchors if anchor.get("filename")))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]


def _detect_polish_issues(markdown: str, style_profile: StyleProfile) -> list[str]:
    issues: list[str] = []
    lower = markdown.lower()
    hits = [phrase for phrase in style_profile.banned_generic_phrases if phrase.lower() in lower]
    if hits:
        issues.append(f"generic_phrases={','.join(hits[:6])}")
    has_contrast = any(marker in lower for marker in ["however", "but ", "although", "while "])
    if not has_contrast:
        issues.append("missing_contrast_point")
    missing_signature = []
    for move in style_profile.signature_moves[:4]:
        token = move.lower().split()[0]
        if token and token not in lower:
            missing_signature.append(move)
    if missing_signature:
        issues.append("missing_signature_moves")
    return issues


def generate_draft(
    transcript_path: Path,
    settings: Settings,
    auto_rewrite_enabled: bool | None = None,
    max_rewrite_passes: int | None = None,
) -> Path:
    validate_for_drafting(settings)
    transcript_payload = _read_transcript_payload(transcript_path)
    transcript_id = str(transcript_payload["id"])
    transcript_text = str(transcript_payload["text"])
    logger.info("Generating draft from transcript %s", transcript_path)

    logger.info("retrieval | selecting style anchors (method=%s)", settings.retrieval_method)
    selection = select_style_anchors(transcript_text, settings)
    style_anchors = selection.anchors
    similarity_scores = selection.scores
    retrieval_method = selection.method
    log_retrieval_summary(
        logger=logger,
        method=retrieval_method,
        results=selection.ranked,
        selected=[anchor["filename"] for anchor in style_anchors],
        reason=selection.reason,
        retrieval_log_level=settings.retrieval_log_level,
        debug_context=selection.debug_context,
    )

    client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
    )
    style_profile: StyleProfile | None = None
    style_profile_path: Path | None = None
    style_client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.style_profile_model or settings.ollama_model,
    )
    if settings.style_synthesis_enabled:
        anchor_docs = _load_anchor_docs(style_anchors[: settings.style_top_k_anchors], settings)
        style_id = str(uuid.uuid4()) if settings.style_profile_cache == "per_run" else _style_cache_name(style_anchors)
        style_profile_path = _style_profiles_dir(settings) / f"style_{style_id}.json"
        if style_profile_path.exists() and settings.style_profile_cache == "per_anchor_set":
            style_profile = StyleProfile.from_json(read_text(style_profile_path))
        else:
            if len(anchor_docs) < settings.style_min_anchors:
                logger.warning("style | insufficient anchors for synthesis; using fallback profile")
                style_profile = default_style_profile([doc.filename for doc in anchor_docs])
            else:
                style_profile = synthesize_style_profile(
                    anchors=anchor_docs,
                    llm_client=style_client,
                    messages_builder=build_style_profile_messages,
                    min_anchors=settings.style_min_anchors,
                )
            write_text(style_profile_path, style_profile.to_json())
        logger.info("style | synthesized profile from anchors=%s", len(anchor_docs))

    draft_id = str(uuid.uuid4())
    created_at = iso_utc_now()
    draft_md_path, draft_json_path = build_draft_paths(transcript_id, draft_id, settings)

    messages = build_draft_messages(
        transcript_text,
        style_anchors=style_anchors,
        draft_style=settings.draft_style,
        voice_tone=settings.voice_tone,
        style_profile=style_profile,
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
            style_profile=style_profile,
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
            style_profile=style_profile,
        )
        repaired = client.chat(repair_messages)
        markdown = _normalize_markdown_output(repaired)
        markdown, final_warnings = ensure_required_sections(markdown)
        if final_warnings:
            logger.warning(
                "Section repair pass completed but warnings remain: %s",
                "; ".join(final_warnings),
            )

    if settings.style_polish in {"light", "strict"} and style_profile:
        issues = _detect_polish_issues(markdown, style_profile)
        if issues:
            polish_messages = build_style_polish_messages(
                draft_markdown=markdown,
                style_profile=style_profile,
                issues=issues,
                strictness=settings.style_polish,
            )
            polished = style_client.chat(polish_messages)
            markdown = polished.strip() or markdown

    effective_profile = style_profile or default_style_profile([])
    effective_auto_rewrite = settings.auto_rewrite_enabled if auto_rewrite_enabled is None else auto_rewrite_enabled
    effective_max_passes = max_rewrite_passes if max_rewrite_passes is not None else settings.auto_rewrite_max_passes
    stall_passes = settings.auto_rewrite_stall_passes
    min_issue_reduction = settings.auto_rewrite_min_issue_reduction
    min_voice_improvement = settings.auto_rewrite_min_voice_improvement
    rewrite_model = settings.auto_rewrite_model or settings.style_profile_model or settings.ollama_model
    rewrite_client = OllamaClient(base_url=settings.ollama_base_url, model=rewrite_model)
    rewrite_pass_files: list[str] = []

    evaluation = evaluate_draft(markdown, effective_profile, transcript_text=transcript_text)
    logger.info("style | voice_match=%s reasons=%s", evaluation.score, "; ".join(evaluation.reasons))

    if effective_auto_rewrite:
        p0_path = draft_md_path.with_name(f"{draft_md_path.stem}_p0.md")
        write_text(p0_path, markdown)
        rewrite_pass_files.append(str(p0_path))

        best_markdown = markdown
        best_eval = evaluation
        best_pass = 0
        consecutive_stall = 0

        if evaluation.issues.total_issue_count == 0:
            logger.info("rewrite | accepted pass=0 voice=%s issues=0", evaluation.voice_match_score)
        else:
            for pass_num in range(1, effective_max_passes + 1):
                rewrite_result = rewrite_sections(
                    draft_md=markdown,
                    transcript=transcript_text,
                    profile=effective_profile,
                    evaluation=evaluation,
                    llm_client=rewrite_client,
                    selected_anchor_filenames=[anchor["filename"] for anchor in style_anchors],
                )
                candidate_markdown = rewrite_result.markdown
                pass_path = draft_md_path.with_name(f"{draft_md_path.stem}_p{pass_num}.md")
                write_text(pass_path, candidate_markdown)
                rewrite_pass_files.append(str(pass_path))

                candidate_eval = evaluate_draft(candidate_markdown, effective_profile, transcript_text=transcript_text)
                logger.info(
                    "rewrite | pass=%s/%s voice=%s issues=%s (generic=%s section=%s)",
                    pass_num,
                    effective_max_passes,
                    candidate_eval.voice_match_score,
                    candidate_eval.issues.total_issue_count,
                    len(candidate_eval.issues.generic_phrases),
                    len(candidate_eval.issues.section_warnings),
                )

                is_better = (
                    candidate_eval.issues.total_issue_count < best_eval.issues.total_issue_count
                    or (
                        candidate_eval.issues.total_issue_count == best_eval.issues.total_issue_count
                        and candidate_eval.voice_match_score > best_eval.voice_match_score
                    )
                )
                if is_better:
                    best_markdown = candidate_markdown
                    best_eval = candidate_eval
                    best_pass = pass_num

                issue_delta = evaluation.issues.total_issue_count - candidate_eval.issues.total_issue_count
                voice_delta = candidate_eval.voice_match_score - evaluation.voice_match_score
                improved = issue_delta >= min_issue_reduction or voice_delta > min_voice_improvement
                consecutive_stall = 0 if improved else consecutive_stall + 1

                markdown = candidate_markdown
                evaluation = candidate_eval

                if candidate_eval.issues.total_issue_count == 0:
                    logger.info(
                        "rewrite | accepted pass=%s voice=%s issues=0",
                        pass_num,
                        candidate_eval.voice_match_score,
                    )
                    break
                if consecutive_stall >= stall_passes:
                    logger.info(
                        "rewrite | stopped (stall) pass=%s voice=%s issues=%s",
                        pass_num,
                        candidate_eval.voice_match_score,
                        candidate_eval.issues.total_issue_count,
                    )
                    break
            else:
                logger.info(
                    "rewrite | stopped (max_passes) pass=%s voice=%s issues=%s",
                    effective_max_passes,
                    evaluation.voice_match_score,
                    evaluation.issues.total_issue_count,
                )

        markdown = best_markdown
        evaluation = best_eval
        logger.info(
            "rewrite | final selected pass=%s voice=%s issues=%s",
            best_pass,
            evaluation.voice_match_score,
            evaluation.issues.total_issue_count,
        )
    else:
        logger.info("rewrite | disabled")

    generic_hits = detect_generic_phrases(markdown)
    if generic_hits:
        logger.warning(
            "Generic review phrases detected: %s. Consider revising for more specificity.",
            ", ".join(generic_hits),
        )

    extracted = _extract_metadata_from_markdown(markdown)
    voice_match = score_voice_match(markdown, effective_profile)
    write_text(draft_md_path, markdown)
    write_json(
        draft_json_path,
        {
            "id": draft_id,
            "transcript_id": transcript_id,
            "created_at": created_at,
            "audio_path": str(transcript_payload.get("audio_path", "")),
            "transcript_paths": {
                "json": str(transcript_payload.get("transcript_json_path", "")),
                "txt": str(transcript_payload.get("transcript_txt_path", "")),
            },
            "ollama_model": settings.ollama_model,
            "llm_model": settings.ollama_model,
            "title_options": extracted["title_options"],
            "chosen_title": extracted["chosen_title"],
            "tags": extracted["tags"],
            "draft_path": str(draft_md_path),
            "markdown_path": str(draft_md_path),
            "retrieval_method": retrieval_method,
            "embedding_model": settings.openai_embedding_model if retrieval_method == "embeddings" else None,
            "style_anchors": [anchor["filename"] for anchor in style_anchors],
            "similarity_scores": similarity_scores,
            "voice_tone": settings.voice_tone,
            "status": "draft",
            "content_hash": hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
            "style_profile_path": str(style_profile_path) if style_profile_path else None,
            "voice_match_score": voice_match["score"],
            "voice_match_reasons": voice_match["reasons"],
            "auto_rewrite_enabled": effective_auto_rewrite,
            "auto_rewrite_max_passes": effective_max_passes,
            "auto_rewrite_stall_passes": stall_passes,
            "auto_rewrite_min_issue_reduction": min_issue_reduction,
            "auto_rewrite_min_voice_improvement": min_voice_improvement,
            "rewrite_pass_files": rewrite_pass_files,
        },
    )
    logger.info("Draft markdown saved to %s", draft_md_path)
    return draft_md_path


def run_pipeline(
    audio_path: Path,
    settings: Settings,
    auto_rewrite_enabled: bool | None = None,
    max_rewrite_passes: int | None = None,
) -> tuple[Path, Path]:
    transcript_json_path = transcribe_audio(audio_path, settings)
    draft_markdown_path = generate_draft(
        transcript_json_path,
        settings,
        auto_rewrite_enabled=auto_rewrite_enabled,
        max_rewrite_passes=max_rewrite_passes,
    )
    return transcript_json_path, draft_markdown_path


def get_draft_preview_lines(draft_path: Path, max_lines: int = 30) -> list[str]:
    content = read_text(draft_path)
    lines = content.splitlines()
    return lines[:max_lines]
