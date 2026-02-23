from __future__ import annotations

from pensive_ai_pipeline.style.evaluation import evaluate_draft
from pensive_ai_pipeline.style.profile import StyleProfile


def score_voice_match(draft_text: str, style_profile: StyleProfile) -> dict[str, object]:
    evaluation = evaluate_draft(draft_text, style_profile, transcript_text=None)
    return {"score": evaluation.score, "reasons": evaluation.reasons}
