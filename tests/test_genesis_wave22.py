"""Genesis wave 22: aspect pack, negative bank, edges."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.aspect_pack import export_aspects
from utils.generation.edge_detect import edge_detect
from utils.prompt.negative_bank import NegativeBank, save_bank


def test_aspect_negative_edges(tmp_path: Path):
    img = Image.new("RGB", (160, 90), (30, 30, 30))
    img.paste((200, 180, 100), (100, 20, 140, 70))
    rep = export_aspects(img, tmp_path, stem="a", scale=0.1)
    assert "1x1" in rep.written and Path(rep.written["1x1"]).is_file()

    bank = NegativeBank()
    text = bank.compose("anatomy", "text")
    assert "extra fingers" in text and "watermark" in text
    save_bank(bank, tmp_path / "neg.json")

    edges = edge_detect(img)
    assert edges.size == img.size and edges.mode == "RGB"
