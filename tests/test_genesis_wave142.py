"""Genesis wave 142: block-matching flow proxy."""

from __future__ import annotations

from PIL import Image, ImageDraw
from pipelines.video.flow_proxy import block_flow


def test_block_flow_detects_shift():
    a = Image.new("RGB", (64, 64), (0, 0, 0))
    b = Image.new("RGB", (64, 64), (0, 0, 0))
    draw_a = ImageDraw.Draw(a)
    draw_b = ImageDraw.Draw(b)
    draw_a.rectangle([20, 20, 36, 36], fill=(255, 255, 255))
    draw_b.rectangle([24, 20, 40, 36], fill=(255, 255, 255))  # +4 x
    dx, dy, stats = block_flow(a, b, block=8, search=4)
    assert dx.shape[0] > 0
    assert stats.mean_mag >= 0.0
    # somewhere near the block should prefer positive dx
    assert float(dx.max()) >= 1.0
