"""Genesis wave 189: aspect ratio helpers."""

from __future__ import annotations

from utils.generation.aspect_ratio import nearest_standard, parse_aspect, size_for_aspect


def test_aspect_ratio():
    assert abs(parse_aspect("16:9") - 16 / 9) < 1e-9
    assert abs(parse_aspect((4, 3)) - 4 / 3) < 1e-9
    w, h = size_for_aspect(16 / 9, long_edge=1920)
    assert w == 1920 and abs(w / h - 16 / 9) < 0.01
    assert nearest_standard(1.77) in (16 / 9, 21 / 9)
