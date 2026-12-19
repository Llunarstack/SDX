"""Genesis wave 600: absdiff + grain_tokens."""

from __future__ import annotations

from utils.prompt.grain_tokens import grain_tokens
from utils.world.absdiff import absdiff


def test_absdiff_and_grain():
    assert abs(absdiff(10, 7) - 3.0) < 1e-12
    assert "grain" in grain_tokens()
