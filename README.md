# Pensive AI Pipeline (MVP+)

CLI-first pipeline:

`audio -> Whisper transcription -> style-anchor selection -> Ollama draft -> approval -> publish queue artifact`

## Requirements

- Python 3.11+
- OpenAI API key (`OPENAI_API_KEY`) for Whisper transcription
- Ollama running locally

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Configure `.env`:

- `OPENAI_API_KEY` (required for transcription)
- `OPENAI_WHISPER_MODEL` (default `whisper-1`)
- `OLLAMA_BASE_URL` (default `http://localhost:11434`)
- `OLLAMA_MODEL` (default `llama3.1:8b`)
- `LOG_LEVEL` (default `INFO`)
- `CORPUS_DIR` (default `data/corpus_posts`)
- `CORPUS_TOP_K` (default `3`)
- `CORPUS_MAX_DOCS` (default `50`)
- `CORPUS_EXCERPT_CHARS` (default `1000`)

## Voice Alignment Corpus

Place 5-30 prior blog posts in `data/corpus_posts/` as `.md` or `.txt`.

- Use meaningful filenames (`YYYY-MM-DD-title.md` is recommended).
- Keep personal voice examples representative of your current writing style.
- Do not put secrets in corpus files.

The pipeline uses TF-IDF + cosine similarity to pick the top 3 relevant posts and passes excerpts to Ollama as style anchors.

## Ollama Quick Start

```bash
ollama serve
ollama list
```

If the model is missing, pull one:

```bash
ollama pull llama3.1:8b
```

## CLI Commands

Show help:

```bash
PYTHONPATH=src python -m pensive_ai_pipeline.cli --help
```

Check corpus:

```bash
PYTHONPATH=src python -m pensive_ai_pipeline.cli corpus-check
```

Transcribe:

```bash
PYTHONPATH=src python -m pensive_ai_pipeline.cli transcribe --audio data/raw_audio/sample.wav
```

Draft from transcript JSON or txt:

```bash
PYTHONPATH=src python -m pensive_ai_pipeline.cli draft --transcript data/transcripts/sample_<uuid>.json
```

Run end-to-end (transcribe + draft):

```bash
PYTHONPATH=src python -m pensive_ai_pipeline.cli run --audio data/raw_audio/sample.wav
```

Approve/reject a draft:

```bash
PYTHONPATH=src python -m pensive_ai_pipeline.cli approve --draft data/drafts/draft_<transcript_id>_<draft_id>.md
```

Optional non-interactive approval:

```bash
PYTHONPATH=src python -m pensive_ai_pipeline.cli approve --draft data/drafts/draft_<transcript_id>_<draft_id>.md --yes
```

## Example Output Files

- Transcript JSON: `data/transcripts/sample_4f4d5d76-....json`
- Transcript text: `data/transcripts/sample_4f4d5d76-....txt`
- Draft markdown: `data/drafts/draft_<transcript_id>_<draft_id>.md`
- Draft metadata: `data/drafts/draft_<transcript_id>_<draft_id>.json`
- Publish artifact: `data/publish_queue/<draft_id>_<title>_approved.json`

## Sample End-to-End Run

```bash
PYTHONPATH=src python -m pensive_ai_pipeline.cli run --audio data/raw_audio/book_review.m4a
PYTHONPATH=src python -m pensive_ai_pipeline.cli approve --draft data/drafts/draft_<transcript_id>_<draft_id>.md
```

Sample logs from `run`:

```text
INFO | pensive_ai_pipeline.pipeline | Selected style anchors: 2024-09-10-book-a.md, 2024-10-05-book-b.md, 2023-12-11-review-notes.md
INFO | pensive_ai_pipeline.pipeline | Draft markdown saved to data/drafts/draft_<transcript_id>_<draft_id>.md
```

## Optional `make run`

You can add a convenience target:

```make
run:
	PYTHONPATH=src python -m pensive_ai_pipeline.cli run --audio data/raw_audio/sample.wav
```

`make` is optional.

## Cost Note

Whisper transcription uses the OpenAI API and incurs usage charges on your OpenAI account.

## Troubleshooting

- Anchors not found:
  - Run `corpus-check` and confirm files exist under `data/corpus_posts/`.
  - Ensure files are `.md` or `.txt`.
- Low similarity / weak voice matching:
  - Add more relevant prior posts (target at least 5).
  - Use posts similar to your current topic and tone.
- Prompt too large:
  - Reduce `CORPUS_EXCERPT_CHARS` or `CORPUS_MAX_DOCS`.
- If you see placeholder text:
  - The system retries once automatically with a stricter rewrite prompt.
