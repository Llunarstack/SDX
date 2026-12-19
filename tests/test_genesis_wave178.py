"""Genesis wave 178: channel histograms."""

from __future__ import annotations

from PIL import Image
from utils.generation.channel_histogram import channel_histograms, hist_l1


def test_channel_histograms():
    a = Image.new("RGB", (8, 8), (0, 0, 0))
    b = Image.new("RGB", (8, 8), (255, 0, 0))
    ha, hb = channel_histograms(a), channel_histograms(b)
    assert len(ha["r"]) == 16
    assert hist_l1(ha, hb) > 0
