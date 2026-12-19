"""Genesis wave 56: bokeh, session notes."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.bokeh_dots import bokeh_dots
from utils.world.session_notes import Note, append_note, read_notes


def test_bokeh_notes(tmp_path: Path):
    img = Image.new("RGB", (48, 48), (20, 20, 20))
    img.paste((250, 250, 200), (20, 20, 28, 28))
    assert bokeh_dots(img, n=5, threshold=0.5).size == img.size
    append_note(tmp_path / "p", Note(text="try warmer key", tags=["lighting"]))
    assert read_notes(tmp_path / "p")[0]["text"].startswith("try")
