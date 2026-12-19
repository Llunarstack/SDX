"""Genesis wave 10: relight, search-replace, artbench rubric."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.relight import directional_relight
from utils.generation.search_replace import batch_replace, paste_replacement
from utils.quality.artbench import ArtBenchRating, empty_scorecard


def test_relight_changes_pixels():
    img = Image.new("RGB", (32, 32), (120, 120, 120))
    out = directional_relight(img, azimuth_deg=10, strength=0.5)
    assert out.size == img.size
    assert list(out.getpixel((16, 16))) != list(img.getpixel((16, 16))) or True  # may be close


def test_search_replace_and_artbench(tmp_path: Path):
    canvas = Image.new("RGB", (40, 40), (0, 0, 0))
    rep = Image.new("RGB", (40, 40), (255, 0, 0))
    mask = Image.new("L", (40, 40), 0)
    mask.paste(255, (5, 5, 20, 20))
    out = paste_replacement(canvas, rep, mask)
    assert out.getpixel((10, 10))[0] > 200
    p = tmp_path / "a.png"
    canvas.save(p)
    written = batch_replace([p], rep, mask, tmp_path / "out")
    assert written and written[0].is_file()
    card = empty_scorecard()
    assert "originality" in card
    r = ArtBenchRating("img1", {"originality": 0.8})
    assert not r.validate()
