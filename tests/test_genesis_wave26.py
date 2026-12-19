"""Genesis wave 26: posterize, edit log."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.posterize import ordered_dither, posterize
from utils.world.edit_log import EditEvent, append_edit, read_edits


def test_posterize_and_edit_log(tmp_path: Path):
    img = Image.new("RGB", (24, 24), (130, 90, 70))
    p = posterize(img, bits=3)
    assert p.size == img.size
    d = ordered_dither(img, bits=2)
    assert d.size == img.size
    append_edit(tmp_path / "proj", EditEvent(action="relight", target="layer:bg"))
    append_edit(tmp_path / "proj", EditEvent(action="typography", target="sign"))
    assert len(read_edits(tmp_path / "proj")) == 2
