"""Genesis wave 39: finish chain, meta sidecar."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.exif_stub import read_sidecar, write_sidecar
from utils.generation.finish_chain import default_polish_chain, run_chain


def test_finish_and_sidecar(tmp_path: Path):
    img = Image.new("RGB", (24, 24), (90, 90, 90))
    img.paste((180, 180, 180), (6, 6, 18, 18))
    out, report = run_chain(img, default_polish_chain())
    assert out.size == img.size
    assert report.steps == ["local_contrast", "unsharp"]
    p = tmp_path / "x.png"
    img.save(p)
    side = write_sidecar(p, prompt="test", seed=3, model="sdx")
    assert side.is_file()
    meta = read_sidecar(p)
    assert meta and meta["seed"] == 3
