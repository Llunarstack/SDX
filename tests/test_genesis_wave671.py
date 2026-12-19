"""Genesis wave 671: style_mix_tokens."""

from __future__ import annotations

from utils.prompt.style_mix_tokens import style_mix_tokens


def test_style_mix_tokens():
    assert style_mix_tokens(["noir", " fog ", ""]) == "noir, fog"
