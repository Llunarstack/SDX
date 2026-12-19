"""Token / character budget helpers for prompt graphs and DNA bundles."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class BudgetReport:
    chars: int
    approx_tokens: int
    limit_chars: int
    ok: bool
    truncated: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def approx_tokens(text: str) -> int:
    """Whitespace + punctuation rough token estimate (~4 chars/token fallback)."""
    parts = [p for p in text.replace("\n", " ").split(" ") if p]
    if not parts:
        return max(1, len(text) // 4) if text else 0
    return len(parts)


def enforce_budget(text: str, *, limit_chars: int = 1500) -> BudgetReport:
    text = text or ""
    truncated = text if len(text) <= limit_chars else text[: max(0, limit_chars - 1)].rstrip() + "…"
    return BudgetReport(
        chars=len(text),
        approx_tokens=approx_tokens(text),
        limit_chars=limit_chars,
        ok=len(text) <= limit_chars,
        truncated=truncated,
    )
