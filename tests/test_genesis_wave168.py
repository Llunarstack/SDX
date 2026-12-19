"""Genesis wave 168: frame aHash/dHash."""

from __future__ import annotations

from PIL import Image, ImageDraw
from pipelines.video.frame_hash import ahash, content_sha, dhash, hamming


def test_frame_hashes():
    a = Image.new("RGB", (32, 32), (10, 10, 10))
    draw_a = ImageDraw.Draw(a)
    draw_a.rectangle([0, 0, 15, 31], fill=(200, 200, 200))
    b = a.copy()
    c = Image.new("RGB", (32, 32), (10, 10, 10))
    draw_c = ImageDraw.Draw(c)
    draw_c.rectangle([16, 0, 31, 31], fill=(200, 200, 200))
    assert ahash(a) == ahash(b)
    assert hamming(ahash(a), ahash(c)) > 0
    assert dhash(a) == dhash(b)
    assert content_sha(a) == content_sha(b)
    assert content_sha(a) != content_sha(c)
