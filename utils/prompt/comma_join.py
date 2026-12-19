"""Alias for style_mix_tokens."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.style_mix_tokens import style_mix_tokens


def comma_join(parts: Sequence[str]) -> str:
    return style_mix_tokens(parts)
