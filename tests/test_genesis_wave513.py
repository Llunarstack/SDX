"""Genesis wave 513: overlay_sequence."""

from __future__ import annotations

from PIL import Image
from pipelines.video.overlay_sequence import overlay_sequence


def test_overlay_sequence():
    base = [Image.new("RGB", (8, 8), (0, 0, 0))]
    over = [Image.new("RGBA", (8, 8), (255, 0, 0, 128))]
    out = overlay_sequence(base, over, opacity=1.0)
    assert len(out) == 1
    assert out[0].size == (8, 8)
