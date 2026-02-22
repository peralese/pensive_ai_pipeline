from __future__ import annotations

import re
from datetime import datetime, timezone

_PLACEHOLDER_PATTERNS = [
    r"\bsummarize the\b",
    r"\bhighlight strengths\b",
    r"\bcall out\b",
    r"\bclose with\b",
    r"\bwrite a\b",
    r"\badd a\b",
    r"\binsert\b",
    r"\btodo\b",
]
_PLACEHOLDER_REGEX = re.compile("|".join(_PLACEHOLDER_PATTERNS), re.IGNORECASE)
_GENERIC_PHRASES = [
    "engaging and immersive",
    "engaging and well-paced",
    "well-written",
    "well-developed characters",
    "excellent performance",
    "highly recommend",
    "must-read",
]
_HEADING_REGEX = re.compile(r"(?m)^##\s+(.+?)\s*$")


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def iso_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def derive_title(content: str) -> str:
    first_line = next((line.strip() for line in content.splitlines() if line.strip()), "Untitled Draft")
    return first_line[:80]


def slugify(value: str) -> str:
    lowered = value.lower().strip()
    compact = re.sub(r"[^a-z0-9]+", "-", lowered)
    return compact.strip("-") or "untitled"


def contains_placeholders(text: str) -> bool:
    return bool(_PLACEHOLDER_REGEX.search(text))


def detect_generic_phrases(text: str) -> list[str]:
    lowered = text.lower()
    found: list[str] = []
    for phrase in _GENERIC_PHRASES:
        if phrase in lowered:
            found.append(phrase)
    return found


def _extract_section(markdown: str, heading: str) -> str:
    pattern = rf"(?is)^##\s*{re.escape(heading)}\s*$\n(.*?)(?=^##\s+|\Z)"
    match = re.search(pattern, markdown, flags=re.MULTILINE)
    if not match:
        return ""
    return match.group(1).strip()


def _count_bullet_lines(section_text: str) -> int:
    return sum(1 for line in section_text.splitlines() if line.strip().startswith("- "))


def _authenticity_check_valid(section_text: str) -> bool:
    cleaned = section_text.strip()
    if not cleaned:
        return False
    if cleaned == "No assumptions made.":
        return True
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return False
    return all(line.startswith("- Assumed: ") for line in lines)


def ensure_required_sections(markdown: str) -> tuple[str, list[str]]:
    warnings: list[str] = []
    required = ["TL;DR", "Body", "Key Takeaways", "Final Thoughts", "Tags", "Authenticity Check"]
    present = {name.strip().lower() for name in _HEADING_REGEX.findall(markdown)}

    for heading in required:
        if heading.lower() not in present:
            warnings.append(f"Missing section heading: {heading}")

    tldr = _extract_section(markdown, "TL;DR")
    tldr_count = _count_bullet_lines(tldr)
    if tldr_count < 3:
        warnings.append("TL;DR must include at least 3 bullet points with substance.")

    takeaways = _extract_section(markdown, "Key Takeaways")
    takeaways_count = _count_bullet_lines(takeaways)
    if takeaways_count < 3:
        warnings.append("Key Takeaways must include at least 3 bullet points with substance.")

    authenticity = _extract_section(markdown, "Authenticity Check")
    if not _authenticity_check_valid(authenticity):
        warnings.append(
            "Authenticity Check must be exactly 'No assumptions made.' or bullet lines prefixed '- Assumed: '."
        )

    return markdown, warnings
