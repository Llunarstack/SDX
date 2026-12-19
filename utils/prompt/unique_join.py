"""Dedupe then comma-join tokens."""

from __future__ import annotations

from collections.abc import Sequence

from utils.prompt.dedupe_tokens import dedupe_tokens
from utils.prompt.style_mix_tokens import style_mix_tokens


def unique_join(parts: Sequence[str]) -> str:
    return style_mix_tokens(dedupe_tokens(parts))
