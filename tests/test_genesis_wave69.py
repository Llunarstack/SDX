"""Genesis wave 69: config overlay, edge sharpen."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.sharpen_edges import sharpen_edges
from utils.world.config_overlay import deep_merge, load_overlay_stack


def test_overlay_sharpen(tmp_path: Path):
    assert deep_merge({"a": 1, "b": {"x": 1}}, {"b": {"y": 2}, "c": 3}) == {
        "a": 1,
        "b": {"x": 1, "y": 2},
        "c": 3,
    }
    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    p1.write_text('{"seed": 1, "size": {"w": 64}}', encoding="utf-8")
    p2.write_text('{"size": {"h": 64}, "steps": 20}', encoding="utf-8")
    merged = load_overlay_stack([p1, p2])
    assert merged["seed"] == 1 and merged["size"]["w"] == 64 and merged["size"]["h"] == 64
    img = Image.new("RGB", (24, 24), (80, 80, 80))
    img.paste((200, 200, 200), (6, 6, 18, 18))
    assert sharpen_edges(img).size == img.size
