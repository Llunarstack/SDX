"""Genesis wave 164: RGB stats."""

from __future__ import annotations

from PIL import Image
from utils.generation.rgb_stats import rgb_stats, stats_delta


def test_rgb_stats():
    a = Image.new("RGB", (8, 8), (10, 20, 30))
    b = Image.new("RGB", (8, 8), (100, 20, 30))
    sa, sb = rgb_stats(a), rgb_stats(b)
    assert abs(sa.mean[0] - 10) < 1e-6
    assert stats_delta(sa, sb) > 50
