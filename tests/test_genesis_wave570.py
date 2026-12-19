"""Genesis wave 570: lens_flare_tokens."""

from __future__ import annotations

from utils.prompt.lens_flare_tokens import lens_flare_tokens


def test_lens_flare_tokens():
    assert "flare" in lens_flare_tokens()
    assert "anamorphic" in lens_flare_tokens(intensity="strong")
