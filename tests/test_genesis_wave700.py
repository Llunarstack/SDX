"""Genesis wave 700: ensure_nonempty + lerp_clamped + quality_tokens."""

from __future__ import annotations

import pytest
from pipelines.video.ensure_nonempty import ensure_nonempty
from utils.prompt.quality_tokens import quality_tokens
from utils.world.lerp_clamped import lerp_clamped


def test_wave700_bundle():
    assert ensure_nonempty([1, 2]) == [1, 2]
    with pytest.raises(ValueError):
        ensure_nonempty([])
    assert abs(lerp_clamped(0, 10, 2) - 10.0) < 1e-12
    assert "quality" in quality_tokens()
