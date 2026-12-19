"""Genesis wave 18: tile seams, emotion DNA, contact sheet, constraint solver."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.contact_sheet import build_contact_sheet, save_contact_sheet
from utils.generation.tile_consistency import feather_seams, measure_seams
from utils.prompt.emotion_dna import blend_with_image, from_prompt, save_emotion_dna
from utils.world.constraint_solver import AABB, overlap_count, resolve_overlaps


def test_tile_emotion_sheet_solver(tmp_path: Path):
    img = Image.new("RGB", (128, 128), (80, 80, 80))
    # Hard vertical seam
    img.paste((200, 200, 200), (64, 0, 128, 128))
    rep = measure_seams(img, tile=64, threshold=0.05)
    assert rep.needs_feather
    fixed = feather_seams(img, tile=64, width=3)
    assert fixed.size == img.size

    dna = from_prompt("a serene calm lake at blue hour")
    assert dna.primary in ("serenity", "melancholy")
    dna2 = blend_with_image(dna, Image.new("RGB", (16, 16), (20, 20, 30)))
    save_emotion_dna(dna2, tmp_path / "e.json")

    sheet = build_contact_sheet(
        [Image.new("RGB", (40, 40), (255, 0, 0)), Image.new("RGB", (40, 40), (0, 255, 0))],
        labels=["a", "b"],
        thumb=32,
    )
    assert sheet.size[0] > 32
    save_contact_sheet(tmp_path / "cs.png", [Image.new("RGB", (20, 20), (1, 2, 3))])

    boxes = [
        AABB("a", 0, 0, 40, 40),
        AABB("b", 20, 20, 60, 60),
    ]
    assert overlap_count(boxes) == 1
    resolved = resolve_overlaps(boxes, canvas_w=100, canvas_h=100, iterations=50, step=3.0)
    assert overlap_count(resolved) == 0
