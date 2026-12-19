"""Genesis wave 33: motion blur, DOF, transaction journal."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from utils.generation.depth_of_field import apply_dof
from utils.generation.motion_blur import motion_blur
from utils.world.transaction_journal import JournalEntry, append_journal, latest, read_journal


def test_blur_dof_journal(tmp_path: Path):
    img = Image.new("RGB", (48, 32), (40, 40, 40))
    img.paste((220, 220, 220), (5, 5, 20, 20))
    blurred = motion_blur(img, length=7, angle_deg=15)
    assert blurred.size == img.size
    depth = Image.new("L", (48, 32), 80)
    depth.paste(200, (5, 5, 20, 20))
    dof = apply_dof(img, depth, focus=0.8, strength=1.5)
    assert dof.size == img.size
    append_journal(tmp_path / "p", JournalEntry(op="motion_blur", payload={"length": 7}))
    append_journal(tmp_path / "p", JournalEntry(op="dof", payload={"focus": 0.8}, parent="prev"))
    assert len(read_journal(tmp_path / "p")) == 2
    assert latest(tmp_path / "p")["op"] == "dof"
