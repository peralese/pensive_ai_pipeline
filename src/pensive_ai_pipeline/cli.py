from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pensive_ai_pipeline.config import load_settings
from pensive_ai_pipeline.logger import setup_logger
from pensive_ai_pipeline.pipeline import (
    generate_draft,
    get_corpus_diagnostics,
    run_pipeline,
    transcribe_audio,
)
from pensive_ai_pipeline.publish.workflow import (
    approve_draft,
    latest_draft_path,
    list_draft_manifests,
    list_queue_items,
    publish_all,
    publish_queue_item,
    queue_counts,
    queue_status_json,
)
from pensive_ai_pipeline.vectorstore.indexer import index_corpus, is_index_stale
from pensive_ai_pipeline.vectorstore.store import SQLiteVectorStore

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pensive-ai-pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    transcribe_parser = subparsers.add_parser("transcribe", help="Transcribe audio via Whisper API.")
    transcribe_parser.add_argument("--audio", required=True, help="Path to input audio file.")

    draft_parser = subparsers.add_parser("draft", help="Generate cleaned draft via Ollama.")
    draft_parser.add_argument("--transcript", required=True, help="Path to transcript file (md/txt/json).")

    run_parser = subparsers.add_parser("run", help="Run transcription then draft generation.")
    run_parser.add_argument("--audio", required=True, help="Path to input audio file.")
    run_parser.add_argument(
        "--no-auto-rewrite",
        dest="auto_rewrite",
        action="store_false",
        help="Disable iterative style rewrite passes for this run.",
    )
    run_parser.set_defaults(auto_rewrite=None)
    run_parser.add_argument(
        "--auto-rewrite-max-passes",
        type=int,
        default=None,
        help="Override max auto rewrite passes.",
    )

    list_drafts = subparsers.add_parser("list-drafts", help="List recent draft manifests.")
    list_drafts.add_argument("--all", action="store_true", help="Show all draft manifests.")
    list_drafts.add_argument("--limit", type=int, default=10, help="Max drafts to list (default: 10).")
    list_drafts.add_argument("--last", action="store_true", help="Print only the most recent draft markdown path.")

    approve_parser = subparsers.add_parser("approve", help="Approve a draft and queue it for publishing.")
    approve_group = approve_parser.add_mutually_exclusive_group(required=True)
    approve_group.add_argument("--id", help="Draft UUID.")
    approve_group.add_argument("--draft", help="Path to draft markdown file.")
    approve_group.add_argument("--last", action="store_true", help="Approve the most recent draft.")
    approve_parser.add_argument("--force", action="store_true", help="Override status/hash/idempotency checks.")
    approve_parser.add_argument("--image-url", default=None, help="Optional image URL for publishing backends.")
    approve_parser.add_argument("--image-alt", default=None, help="Optional image alt text.")

    queue_status_parser = subparsers.add_parser("queue-status", help="List queued and published items.")
    queue_status_parser.add_argument("--limit", type=int, default=10, help="Max recent items to show.")
    queue_status_parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    publish_parser = subparsers.add_parser("publish", help="Publish a queued item using stub publisher.")
    publish_group = publish_parser.add_mutually_exclusive_group(required=True)
    publish_group.add_argument("--id", help="Queue UUID.")
    publish_group.add_argument("--last-approved", action="store_true", help="Publish the most recently queued item.")
    publish_parser.add_argument("--force", action="store_true", help="Republish even if already published.")
    publish_parser.add_argument("--overwrite", action="store_true", help="Overwrite published file if content differs.")
    publish_parser.add_argument("--target", choices=["file", "blogger"], default=None, help="Override publish target.")

    publish_all_parser = subparsers.add_parser("publish-all", help="Publish all queued items.")
    publish_all_parser.add_argument("--force", action="store_true", help="Republish already published items.")
    publish_all_parser.add_argument("--overwrite", action="store_true", help="Overwrite published files if content differs.")
    publish_all_parser.add_argument("--target", choices=["file", "blogger"], default=None, help="Override publish target.")

    style_info_parser = subparsers.add_parser("style-info", help="Show latest synthesized style profile info.")
    style_info_parser.add_argument("--last", action="store_true", help="Show last generated style profile.")

    subparsers.add_parser("corpus-check", help="Inspect local corpus posts used for style matching.")

    index_parser = subparsers.add_parser("index-corpus", help="Build or refresh corpus embeddings index.")
    index_parser.add_argument("--force", action="store_true", help="Re-embed all corpus documents.")
    index_parser.add_argument(
        "--method",
        choices=["embeddings", "tfidf"],
        default=None,
        help="Override retrieval method for this run.",
    )

    subparsers.add_parser("index-info", help="Show vectorstore index information.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    settings = load_settings()
    setup_logger(settings.log_level)

    try:
        if args.command == "transcribe":
            transcript_path = transcribe_audio(Path(args.audio), settings)
            print(f"Transcript created: {transcript_path}")
            return 0

        if args.command == "draft":
            draft_path = generate_draft(Path(args.transcript), settings)
            print(f"Draft created: {draft_path}")
            return 0

        if args.command == "run":
            if args.auto_rewrite_max_passes is not None and args.auto_rewrite_max_passes < 1:
                raise ValueError("--auto-rewrite-max-passes must be >= 1.")
            transcript_path, draft_path = run_pipeline(
                Path(args.audio),
                settings,
                auto_rewrite_enabled=args.auto_rewrite,
                max_rewrite_passes=args.auto_rewrite_max_passes,
            )
            print(f"Transcript created: {transcript_path}")
            print(f"Draft created: {draft_path}")
            return 0

        if args.command == "list-drafts":
            if args.last:
                print(str(latest_draft_path(settings)))
                return 0
            manifests = list_draft_manifests(settings, limit=args.limit, show_all=args.all)
            if not manifests:
                print("No drafts found.")
                return 0
            for manifest in manifests:
                print(
                    f"{manifest.get('created_at')} | id={manifest.get('id')} | "
                    f"title={manifest.get('chosen_title', 'n/a')} | "
                    f"status={manifest.get('status', 'unknown')} | "
                    f"path={manifest.get('draft_path', manifest.get('markdown_path'))}"
                )
            return 0

        if args.command == "approve":
            queue_path = approve_draft(
                settings=settings,
                draft_id=args.id,
                draft_path=Path(args.draft) if args.draft else None,
                use_last=bool(args.last),
                force=args.force,
                image_url=args.image_url,
                image_alt=args.image_alt,
            )
            payload = queue_path.read_text(encoding="utf-8")
            import json as _json  # local import to keep startup lean

            item = _json.loads(payload)
            print(
                f"Queued draft {item.get('draft_path')} as {item.get('id')} "
                f"(slug={item.get('slug')}, checksum={item.get('checksum_sha256')})"
            )
            print(f"Manifest: {queue_path}")
            return 0

        if args.command == "queue-status":
            if args.json:
                print(queue_status_json(settings, limit=args.limit))
                return 0
            items = list_queue_items(settings, include_published=True)
            if not items:
                print("No queued items.")
                return 0
            counts = queue_counts(items)
            print(f"queued={counts['queued']} published={counts['published']} total={counts['total']}")
            recent = sorted(items, key=lambda i: str(i.get("created_at", "")), reverse=True)[: args.limit]
            for item in recent:
                print(
                    f"id={item.get('id')} | created_at={item.get('created_at')} | "
                    f"title={item.get('title')} | slug={item.get('slug')} | status={item.get('status')}"
                )
            return 0

        if args.command == "publish":
            output_path = publish_queue_item(
                settings,
                queue_id=args.id,
                last_approved=bool(args.last_approved),
                force=args.force,
                overwrite=args.overwrite,
                target=args.target,
            )
            chosen = args.id or "last-approved"
            print(f"Published {chosen} -> {output_path}")
            return 0

        if args.command == "publish-all":
            outputs, failures = publish_all(settings, force=args.force, overwrite=args.overwrite, target=args.target)
            if not outputs:
                print("No queued items to publish.")
                if failures:
                    for failed_id, reason in failures:
                        print(f"Failed {failed_id}: {reason}")
                return 0
            for output in outputs:
                print(f"Published: {output}")
            if failures:
                print("Failures:")
                for failed_id, reason in failures:
                    print(f"- {failed_id}: {reason}")
            return 0

        if args.command == "style-info":
            profiles_dir = settings.data_dir / "style_profiles"
            profiles = sorted(profiles_dir.glob("style_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not profiles:
                print("No style profiles found.")
                return 0
            latest = profiles[0]
            from pensive_ai_pipeline.utils.files import read_json  # local import keeps module load light

            profile = read_json(latest)
            print(f"Profile path: {latest}")
            print(f"Anchors: {', '.join(profile.get('source_anchors', []))}")
            print("Top voice rules:")
            for rule in profile.get("voice_rules", [])[:5]:
                print(f"- {rule}")
            print("Top avoid rules:")
            for rule in profile.get("avoid_rules", [])[:5]:
                print(f"- {rule}")
            drafts = sorted((settings.data_dir / "drafts").glob("draft_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            if drafts:
                draft_manifest = read_json(drafts[0])
                if draft_manifest.get("voice_match_score") is not None:
                    print(f"Last voice match score: {draft_manifest.get('voice_match_score')}")
                    print(f"Reasons: {draft_manifest.get('voice_match_reasons', [])}")
            return 0

        if args.command == "corpus-check":
            report = get_corpus_diagnostics(settings)
            print(f"Corpus dir: {settings.corpus_dir}")
            print(f"Corpus file count: {report['count']}")
            print(f"Total corpus size (bytes): {report['total_size_bytes']}")
            names = report["filenames"]
            if names:
                print("Files:")
                for name in names:
                    print(f"- {name}")
            warning = report["warning"]
            if warning:
                print(f"Warning: {warning}")
            vectorstore = report.get("vectorstore", {})
            if vectorstore:
                print(f"Vectorstore path: {vectorstore.get('path')}")
                print(f"Indexed docs: {vectorstore.get('indexed_docs')}")
                if vectorstore.get("missing"):
                    print("Warning: Embeddings index is missing.")
                if vectorstore.get("stale"):
                    print("Warning: Embeddings index appears stale.")
            return 0

        if args.command == "index-corpus":
            method = args.method or settings.retrieval_method
            if method != "embeddings":
                print("Retrieval method is tfidf; no embeddings index needed.")
                return 0
            stats = index_corpus(settings=settings, force=args.force)
            print(f"Corpus docs scanned: {stats.total_docs}")
            print(f"Embeddings indexed: {stats.indexed}")
            print(f"Skipped unchanged: {stats.skipped_unchanged}")
            print(f"Removed missing docs: {stats.removed}")
            return 0

        if args.command == "index-info":
            store = SQLiteVectorStore(settings.vectorstore_path)
            stale, diff = is_index_stale(store, settings)
            print(f"Backend: {settings.vectorstore_backend}")
            print(f"Corpus dir: {settings.corpus_dir}")
            print(f"Vectorstore path: {settings.vectorstore_path}")
            print(f"Indexed docs: {store.count()}")
            print(f"Embedding model: {store.get_metadata('embedding_model') or settings.openai_embedding_model}")
            print(f"Last updated: {store.max_updated_at() or 'n/a'}")
            stale_word = "yes" if stale else "no"
            print(f"stale: {stale_word} (added={len(diff.added)}, modified={len(diff.modified)}, removed={len(diff.removed)})")
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2

    except Exception as exc:
        logger.exception("Command failed: %s", exc)
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
