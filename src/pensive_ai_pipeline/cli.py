from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pensive_ai_pipeline.config import load_settings
from pensive_ai_pipeline.logger import setup_logger
from pensive_ai_pipeline.pipeline import (
    generate_draft,
    get_corpus_diagnostics,
    get_draft_preview_lines,
    publish_draft,
    run_pipeline,
    transcribe_audio,
)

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

    approve_parser = subparsers.add_parser("approve", help="Approve draft and create publish artifact.")
    approve_parser.add_argument("--draft", required=True, help="Path to draft markdown file.")
    approve_parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt.")

    subparsers.add_parser("corpus-check", help="Inspect local corpus posts used for style matching.")
    return parser


def _confirm_approval(skip_prompt: bool) -> bool:
    if skip_prompt:
        return True

    answer = input("Approve for publishing? (y/n): ").strip().lower()
    return answer in {"y", "yes"}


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
            transcript_path, draft_path = run_pipeline(Path(args.audio), settings)
            print(f"Transcript created: {transcript_path}")
            print(f"Draft created: {draft_path}")
            return 0

        if args.command == "approve":
            draft_path = Path(args.draft)
            preview = get_draft_preview_lines(draft_path, max_lines=30)
            print("----- Draft Preview -----")
            for line in preview:
                print(line)
            print("----- End Preview -----")

            approved = _confirm_approval(skip_prompt=args.yes)
            artifact_path = publish_draft(draft_path, settings, approved=approved)
            print(f"Publish artifact created: {artifact_path}")
            print(f"Status: {'approved' if approved else 'rejected'}")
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
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2

    except Exception as exc:
        logger.exception("Command failed: %s", exc)
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
