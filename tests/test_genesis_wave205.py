"""Genesis wave 205: text measure."""

from __future__ import annotations

from utils.generation.text_measure import measure_text


def test_measure_text():
    w, h = measure_text("Hello")
    assert w > 0 and h > 0
