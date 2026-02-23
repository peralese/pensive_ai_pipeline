# Pensive AI Pipeline (Voice-Aligned Drafting System)

## Overview

Pensive AI Pipeline is a personal AI writing assistant that transforms spoken thoughts into structured, voice-aligned blog drafts.

The system combines speech-to-text transcription, style matching from prior writing, and prompt-engineered generation to produce drafts that reflect the author’s authentic voice—not generic AI output.

---

## System Capabilities

- Speech-to-text transcription using OpenAI Whisper
- Style alignment using prior blog posts (corpus)
- Prompt-engineered draft generation via Ollama (local LLM)
- Runtime style synthesis (voice fingerprint from retrieved anchors)
- Voice shaping to match personal writing style
- Anti-generic language enforcement
- Reflective and analytical writing structure
- Humanization layer to reduce overly polished AI tone
- Configurable tone control (`VOICE_TONE`)
- Generic phrase detection and logging for continuous improvement

---

## Workflow

1. Record audio (e.g., book review)
2. Transcribe audio using Whisper API
3. Compare transcript to prior posts (corpus)
4. Select top style anchors
5. Generate draft using Ollama
6. Review and edit
7. Publish

---

## Project Structure

```
data/
  raw_audio/        # Input audio files
  transcripts/      # Transcribed text (JSON/TXT)
  corpus_posts/     # Prior blog posts for style matching
  drafts/           # Generated markdown drafts
  style_profiles/   # Synthesized per-run style fingerprints
  publish_queue/    # Approved drafts (future use)

src/
  pensive_ai_pipeline/
    cli.py
    pipeline.py
    config.py
    publish/
      models.py
      publisher.py
      file_publisher.py
    llm/
      prompts.py
    utils/
      text.py

tests/
```

---

## Installation

### 1. Clone repo

```
git clone <repo>
cd pensive_ai_pipeline
```

### 2. Create virtual environment

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment

Create `.env`:

```
OPENAI_API_KEY=your_key
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
VOICE_TONE=balanced
EMBEDDINGS_PROVIDER=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
VECTORSTORE_BACKEND=sqlite
VECTORSTORE_PATH=data/vectorstore/pensive_vectors.sqlite
RETRIEVAL_METHOD=embeddings
EMBEDDINGS_BATCH_SIZE=16
EMBEDDINGS_MAX_CHARS_PER_DOC=20000
AUTO_REINDEX_CORPUS=true
AUTO_REINDEX_MODE=auto
AUTO_REINDEX_MAX_FILES=500
CORPUS_STALE_CHECK=hash
RETRIEVAL_LOG_LEVEL=summary
```

`RETRIEVAL_LOG_LEVEL` options:
- `off` → method line only
- `summary` → method + match scores + selected anchors
- `debug` → summary plus extra retrieval diagnostics

---

## Usage

Run pipeline:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli run --audio data/raw_audio/sample.m4a
```

Run with iterative auto-rewrite (Step C.2):

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli run --audio data/raw_audio/sample.m4a --auto-rewrite-max-passes 5
```

Disable auto rewrite for a one-pass draft:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli run --audio data/raw_audio/sample.m4a --no-auto-rewrite
```

Output:
- Transcript → `data/transcripts/`
- Draft → `data/drafts/`
- Rewrite pass versions (if enabled) → `data/drafts/draft_<...>_p0.md`, `..._p1.md`, `..._pN.md`

## Manual Approval + Publish Queue (Step C)

Step C adds a manual safety gate before publishing.

1. Generate draft:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli run --audio data/raw_audio/sample.m4a
```

2. List draft manifests:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli list-drafts
```

3. Approve reviewed draft (choose one):

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli approve --last
PYTHONPATH=src python -m pensive_ai_pipeline.cli approve --draft data/drafts/draft_<...>.md
```

4. Check queue:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli queue-status
PYTHONPATH=src python -m pensive_ai_pipeline.cli queue-status --json
```

5. Publish one approved item:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli publish --last-approved
PYTHONPATH=src python -m pensive_ai_pipeline.cli publish --id <queue_id>
```

Or publish all queued items:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli publish-all
```

Publish output is written to `data/published/<slug>.md` and includes YAML frontmatter.
If the draft changed after approval, publish refuses unless `--force`.
If the target file exists with different content, publish refuses unless `--overwrite`.
WordPress (and other platforms) are intentionally deferred to later steps.

### Blogger Publisher (Option 1)

You can publish approved queue items to Google Blogger.

Required env:

- `PUBLISH_TARGET=blogger` (or pass `--target blogger`)
- `BLOGGER_BLOG_ID=<your_blog_id>`
- `BLOGGER_CLIENT_SECRETS=<path/to/client_secret.json>`
- `BLOGGER_TOKEN_PATH=data/blogger/token.json` (default)

First run opens OAuth installed-app flow and stores token at `BLOGGER_TOKEN_PATH`.

Approve with optional image URL:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli approve --last --image-url "https://example.com/cover.jpg" --image-alt "Cover image"
```

Publish to Blogger:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli publish --last-approved --target blogger
```

Notes:
- Image upload is not implemented; `image_url` must be publicly accessible.
- Markdown is converted to HTML for Blogger content.

---

## Style Synthesis Engine (Voice Fingerprint)

When style anchors are selected, the pipeline synthesizes a compact `StyleProfile` and injects it into draft generation as writing constraints.

- Profiles are saved to `data/style_profiles/style_<id>.json`
- Draft manifests include:
  - `style_profile_path`
  - `voice_match_score`
  - `voice_match_reasons`
- Logs include:
  - `INFO | style | synthesized profile from anchors=<n>`
  - `INFO | style | voice_match=<score> reasons=...`

Inspect the latest profile:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli style-info --last
```

Style knobs:

- `STYLE_SYNTHESIS_ENABLED=true|false`
- `STYLE_PROFILE_CACHE=per_run|per_anchor_set`
- `STYLE_POLISH=off|light|strict`
- `STYLE_TOP_K_ANCHORS=3`
- `STYLE_MIN_ANCHORS=2`
- `STYLE_PROFILE_MODEL=` (optional override; defaults to `OLLAMA_MODEL`)

Auto rewrite knobs:

- `AUTO_REWRITE_ENABLED=true`
- `AUTO_REWRITE_MAX_PASSES=5`
- `AUTO_REWRITE_STALL_PASSES=2`
- `AUTO_REWRITE_MIN_ISSUE_REDUCTION=1`
- `AUTO_REWRITE_MIN_VOICE_IMPROVEMENT=0.0`
- `AUTO_REWRITE_MODEL=` (optional; defaults to style model / draft model)

Expected logs during rewrite:

- `rewrite | pass=1/5 voice=84 issues=3 (generic=2 section=1)`
- `rewrite | accepted pass=3 voice=92 issues=0`
- `rewrite | stopped (stall) pass=4 voice=91 issues=1`

Safety notes:
- Rewrites are transcript-grounded and instructed not to invent facts.
- Rewrites are instructed to avoid meta commentary about pipeline edits.

---

## Voice Alignment

The system uses prior blog posts stored in `data/corpus_posts/` to guide tone and style.

Current method:
- Embeddings + cosine similarity (default)

Fallback method:
- TF-IDF + cosine similarity (`RETRIEVAL_METHOD=tfidf`)

Selected posts are used as **style anchors** to influence:
- Tone
- Structure
- Writing rhythm

### Embeddings Index Commands

Build/update corpus embeddings:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli index-corpus
```

Force full rebuild:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli index-corpus --force
```

Inspect index metadata:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli index-info
```

---

## Voice Tone Configuration

```
VOICE_TONE = strict | balanced | loose
```

- strict → formal, structured
- balanced → default; reflective + polished
- loose → more conversational, slightly informal

---

## Generic Phrase Detection

The pipeline detects common generic phrases:

- well-written
- highly recommend
- engaging and immersive

When detected, a warning is logged:

```
WARNING | Generic review phrases detected...
```

This helps improve output quality over time.

If `corpus-check` reports missing/stale embeddings index, run:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli index-corpus
```

## Automatic Corpus Reindexing

When `RETRIEVAL_METHOD=embeddings`, the pipeline checks corpus/index staleness before anchor retrieval.

Default behavior:
- `AUTO_REINDEX_MODE=auto` automatically rebuilds changed embeddings once per run.

Control behavior with env vars:
- `AUTO_REINDEX_MODE=warn` (warn and continue without rebuilding)
- `AUTO_REINDEX_MODE=error` (fail fast if index is stale)
- `CORPUS_STALE_CHECK=mtime` (faster, less strict than `hash`)

Reindex runs when corpus files are added, removed, or modified.

---

## Output Format

Each draft includes:

- Title
- TL;DR
- Body
- Key Takeaways
- Final Thoughts
- Tags
- Authenticity Check

---

## Status

Production-ready for draft generation with manual review.

Typical flow:

1. Record
2. Run pipeline
3. Light edit
4. Publish

---

## Roadmap

### Step B — Embeddings
- Implemented: local SQLite vectorstore + OpenAI embeddings retrieval
- TF-IDF remains available as fallback

### Step C — Publishing
- Blogger / API integration

### Step D — Multi-output
- LinkedIn summaries
- Short-form content

---

## What This Project Is

A personal writing system designed to:
- Capture ideas via voice
- Preserve writing style
- Accelerate blog creation

Ideal for:
- Book reviews
- Reflection
- Knowledge capture

## 👨‍💻 Author

Erick Perales  
Cloud Migration Architect · AI Automation Advocate  
https://github.com/peralese
