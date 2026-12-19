"""Compose a short moodboard-style token string."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.style_mix_tokens import style_mix_tokens


def moodboard_tokens(refs: Sequence[str], *, limit: int = 6) -> str:
    items = [str(r).strip() for r in refs if str(r).strip()][: max(0, int(limit))]
    return style_mix_tokens(items)
