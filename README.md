# Pensive AI Pipeline (Voice-Aligned Drafting System)

## Overview

Pensive AI Pipeline is a personal AI writing assistant that transforms spoken thoughts into structured, voice-aligned blog drafts.

The system combines speech-to-text transcription, style matching from prior writing, and prompt-engineered generation to produce drafts that reflect the author’s authentic voice—not generic AI output.

---

## System Capabilities

- Speech-to-text transcription using OpenAI Whisper
- Style alignment using prior blog posts (corpus)
- Prompt-engineered draft generation via Ollama (local LLM)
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
  publish_queue/    # Approved drafts (future use)

src/
  pensive_ai_pipeline/
    cli.py
    pipeline.py
    config.py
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
```

---

## Usage

Run pipeline:

```
PYTHONPATH=src python -m pensive_ai_pipeline.cli run --audio data/raw_audio/sample.m4a
```

Output:
- Transcript → `data/transcripts/`
- Draft → `data/drafts/`

---

## Voice Alignment

The system uses prior blog posts stored in `data/corpus_posts/` to guide tone and style.

Current method:
- TF-IDF + cosine similarity

Selected posts are used as **style anchors** to influence:
- Tone
- Structure
- Writing rhythm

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
- Replace TF-IDF with semantic similarity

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