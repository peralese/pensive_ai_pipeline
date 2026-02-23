from __future__ import annotations

from logging import Logger


def log_retrieval_summary(
    logger: Logger,
    method: str,
    results: list[tuple[str, float]],
    selected: list[str],
    reason: str | None = None,
    retrieval_log_level: str = "summary",
    debug_context: dict[str, object] | None = None,
) -> None:
    logger.info("retrieval | method=%s top_k=%s selected=%s", method, len(results), len(selected))

    if retrieval_log_level in {"summary", "debug"}:
        if results:
            matches = ", ".join(f"{name}({score:.3f})" for name, score in results)
        else:
            matches = "none"
        logger.info("retrieval | matches: %s", matches)
        logger.info("retrieval | selected_anchors: %s", ", ".join(selected) if selected else "none")

    if reason:
        logger.warning("retrieval | fallback=%s reason=%s", method, reason)

    if retrieval_log_level == "debug" and debug_context:
        ctx = ", ".join(f"{key}={value}" for key, value in debug_context.items())
        logger.debug("retrieval | debug: %s", ctx)
