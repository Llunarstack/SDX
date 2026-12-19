"""Genesis wave 638: scale_tokens."""

from __future__ import annotations

from utils.prompt.scale_tokens import scale_tokens


def test_scale_tokens():
    assert "epic" in scale_tokens(kind="epic")
