"""Join token strings with comma separators, skipping empties."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.style_mix_tokens import style_mix_tokens


def join_tokens(*parts: str | Sequence[str]) -> str:
    flat: list[str] = []
    for p in parts:
        if isinstance(p, str):
            flat.append(p)
        else:
            flat.extend(str(x) for x in p)
    return style_mix_tokens(flat)
