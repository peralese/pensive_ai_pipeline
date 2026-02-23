from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass(slots=True)
class StyleProfile:
    version: str
    source_anchors: list[str]
    extracted_at: str
    voice_rules: list[str]
    avoid_rules: list[str]
    structure_patterns: list[str]
    tone_markers: list[str]
    sentence_rhythm: dict[str, float | int | str]
    vocabulary_notes: list[str]
    evidence_habits: list[str]
    banned_generic_phrases: list[str]
    signature_moves: list[str]

    def to_prompt_block(self) -> str:
        return (
            "VOICE CONSTRAINTS:\n"
            f"- Source anchors: {', '.join(self.source_anchors) if self.source_anchors else 'none'}\n"
            f"- Voice rules: {' | '.join(self.voice_rules[:12])}\n"
            f"- Avoid rules: {' | '.join(self.avoid_rules[:10])}\n"
            f"- Structure patterns: {' | '.join(self.structure_patterns[:8])}\n"
            f"- Tone markers: {' | '.join(self.tone_markers[:8])}\n"
            f"- Sentence rhythm: {self.sentence_rhythm}\n"
            f"- Vocabulary notes: {' | '.join(self.vocabulary_notes[:8])}\n"
            f"- Evidence habits: {' | '.join(self.evidence_habits[:8])}\n"
            f"- Banned generic phrases: {' | '.join(self.banned_generic_phrases[:12])}\n"
            f"- Signature moves: {' | '.join(self.signature_moves[:8])}"
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> StyleProfile:
        payload = json.loads(raw)
        return cls(
            version=str(payload.get("version", "1.0")),
            source_anchors=[str(x) for x in payload.get("source_anchors", [])],
            extracted_at=str(payload.get("extracted_at", "")),
            voice_rules=[str(x) for x in payload.get("voice_rules", [])],
            avoid_rules=[str(x) for x in payload.get("avoid_rules", [])],
            structure_patterns=[str(x) for x in payload.get("structure_patterns", [])],
            tone_markers=[str(x) for x in payload.get("tone_markers", [])],
            sentence_rhythm=dict(payload.get("sentence_rhythm", {})),
            vocabulary_notes=[str(x) for x in payload.get("vocabulary_notes", [])],
            evidence_habits=[str(x) for x in payload.get("evidence_habits", [])],
            banned_generic_phrases=[str(x) for x in payload.get("banned_generic_phrases", [])],
            signature_moves=[str(x) for x in payload.get("signature_moves", [])],
        )
