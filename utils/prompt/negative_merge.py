"""Merge negative prompt banks without duplicate phrases."""

from __future__ import annotations


def _split_phrases(text: str) -> list[str]:
    parts = []
    for chunk in text.replace("\n", ",").split(","):
        phrase = " ".join(chunk.split()).strip().lower()
        if phrase:
            parts.append(phrase)
    return parts


def merge_negatives(*texts: str, limit: int | None = None) -> str:
    """Stable-unique merge of comma/newline separated negative phrases."""
    seen: set[str] = set()
    ordered: list[str] = []
    for text in texts:
        for phrase in _split_phrases(text or ""):
            if phrase in seen:
                continue
            seen.add(phrase)
            ordered.append(phrase)
            if limit is not None and len(ordered) >= limit:
                return ", ".join(ordered)
    return ", ".join(ordered)
