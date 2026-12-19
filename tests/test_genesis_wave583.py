"""Genesis wave 583: texture_tokens."""

from __future__ import annotations

from utils.prompt.texture_tokens import texture_tokens


def test_texture_tokens():
    assert "metallic" in texture_tokens("metallic")
