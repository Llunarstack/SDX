"""Genesis wave 4: conservation, motion/acoustic DNA, geometry ops, strokes, curriculum."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
from training.curriculum import curriculum_manifest, next_lessons
from utils.audio.acoustic_dna import load_acoustic_dna, save_acoustic_dna
from utils.audio.acoustic_dna import preset as acoustic_preset
from utils.generation.brushstrokes import demo_sketch, rasterize, save_strokes
from utils.generation.conservation import measure_conservation
from utils.prompt.motion_dna import load_motion_dna, mix_motion, motion_prompt_hints, save_motion_dna
from utils.prompt.motion_dna import preset as motion_preset
from utils.world.geometry_ops import GeometryProgram, chair_program


def test_conservation_protected_region():
    before = Image.new("RGB", (32, 32), (10, 20, 30))
    after = before.copy()
    ImageDraw.Draw(after).rectangle([0, 0, 10, 10], fill=(255, 0, 0))
    mask = Image.new("L", (32, 32), 0)
    mask.paste(255, (0, 0, 10, 10))
    rep = measure_conservation(before, after, mask, threshold=0.02)
    assert rep.ok and rep.protected_mae < 0.01
    assert rep.edited_mae > 0.1


def test_motion_and_acoustic_dna(tmp_path: Path):
    m = motion_preset("run")
    assert m.attributes["speed"] > 0.5
    mixed = mix_motion(m, motion_preset("sneak"), 0.3)
    path = save_motion_dna(tmp_path / "m.json", mixed)
    assert load_motion_dna(path).name == "mixed"
    assert "fast" in motion_prompt_hints(m) or "motion" in motion_prompt_hints(m)
    a = acoustic_preset("cathedral")
    ap = save_acoustic_dna(tmp_path / "a.json", a)
    assert load_acoustic_dna(ap).attributes["reverb"] > 0.5


def test_geometry_program_and_strokes(tmp_path: Path):
    prog = chair_program()
    assert any(o.op == "create_primitive" for o in prog.ops)
    roundtrip = GeometryProgram.from_dict(prog.to_dict())
    assert len(roundtrip.ops) == len(prog.ops)
    seq = demo_sketch(64, 64)
    img = rasterize(seq)
    assert img.size == (64, 64) and img.mode == "RGBA"
    save_strokes(tmp_path / "s.json", seq)
    assert (tmp_path / "s.json").is_file()


def test_curriculum():
    man = curriculum_manifest()
    assert man["lessons"]
    nxt = next_lessons(set())
    assert nxt and nxt[0].level == "foundational"
    nxt2 = next_lessons({"geom_01", "mat_01"})
    assert any(L.id == "anat_01" for L in nxt2)
