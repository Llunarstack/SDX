"""Genesis wave 16: scene graph, seed ledger, composition transfer, region memory."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.composition_transfer import BBox, paste_guided, transfer_boxes
from utils.generation.region_memory import RegionMemory, RegionRecord, load_region_memory, save_region_memory
from utils.world.scene_graph import from_labels, save_scene_graph
from utils.world.seed_ledger import SeedEntry, append_entry, find_by_prompt_hash


def test_scene_seed_composition_region(tmp_path: Path):
    g = from_labels(["cat", "mat"], relations=[("n0", "on", "n1")])
    assert not g.validate()
    assert g.neighbors("n0", rel="on") == ["n1"]
    save_scene_graph(g, tmp_path / "g.json")

    e = SeedEntry(seed=7, prompt="a cat on a mat", out=str(tmp_path / "o.png"))
    append_entry(tmp_path / "ledger.jsonl", e)
    hits = find_by_prompt_hash(tmp_path / "ledger.jsonl", e.prompt_hash())
    assert len(hits) == 1

    boxes = transfer_boxes([BBox(10, 10, 50, 50)], src_size=(100, 100), dst_size=(200, 200))
    assert abs(boxes[0].x1 - 100) < 1e-6
    canvas = Image.new("RGB", (200, 200), (0, 0, 0))
    sub = Image.new("RGB", (40, 40), (255, 0, 0))
    out = paste_guided(canvas, sub, boxes[0])
    assert out.getpixel((20, 20))[0] > 200

    mem = RegionMemory()
    mem.touch(RegionRecord("r1", 0, 0, 10, 10, last_prompt="fix"))
    mem.touch(RegionRecord("r2", 1, 1, 9, 9, last_prompt="fix again"))
    assert mem.regions[0].edit_count == 2
    save_region_memory(mem, tmp_path / "rm.json")
    assert load_region_memory(tmp_path / "rm.json").hot_regions()
