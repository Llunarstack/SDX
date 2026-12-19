"""Genesis wave 727: render_engine_tokens."""

from __future__ import annotations

from utils.prompt.render_engine_tokens import render_engine_tokens


def test_render_engine_tokens():
    assert "cycles" in render_engine_tokens("cycles")
