"""Clamp progress percentages for CLI / JSONL status lines."""

from __future__ import annotations


def progress_pct(done: int | float, total: int | float) -> float:
    if total <= 0:
        return 100.0 if done >= 0 else 0.0
    return float(max(0.0, min(100.0, 100.0 * float(done) / float(total))))


def progress_bar(done: int | float, total: int | float, *, width: int = 20) -> str:
    pct = progress_pct(done, total) / 100.0
    filled = int(round(width * pct))
    return "[" + "#" * filled + "-" * (width - filled) + f"] {progress_pct(done, total):5.1f}%"
