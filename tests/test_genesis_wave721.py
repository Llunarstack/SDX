"""Genesis wave 721: validate_fps."""

from __future__ import annotations

from pipelines.video.validate_fps import validate_fps


def test_validate_fps():
    assert validate_fps(0.5) == 1.0
    assert validate_fps(1000) == 240.0
