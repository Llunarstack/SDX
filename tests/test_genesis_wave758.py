"""Genesis wave 758: lens_tokens."""

from __future__ import annotations

from utils.prompt.lens_tokens import lens_tokens


def test_lens_tokens():
    assert "85mm" in lens_tokens(mm=85) or "telephoto" in lens_tokens(mm=85)
