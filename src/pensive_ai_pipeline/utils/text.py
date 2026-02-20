from __future__ import annotations

import re
from datetime import datetime, timezone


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
