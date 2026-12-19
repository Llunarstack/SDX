"""Genesis wave 19: frame pack, opacity ramp, krita adapter."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pipelines.video.frame_pack import load_frame_sequence, write_frame_sequence, zip_frame_sequence
from utils.generation.opacity_ramp import eval_ramp, fade_in_out, sample_ramp
from utils.tools.krita_adapter import open_ora


def test_frames_ramps_krita(tmp_path: Path):
    frames = [Image.new("RGB", (8, 8), (i * 40, 0, 0)) for i in range(3)]
    rep = write_frame_sequence(frames, tmp_path / "fr")
    assert rep.frame_count == 3
    z = zip_frame_sequence(tmp_path / "fr", tmp_path / "fr.zip")
    assert z.is_file()
    assert len(load_frame_sequence(tmp_path / "fr")) == 3

    keys = fade_in_out(hold=0.5)
    assert eval_ramp(keys, 0.0) == 0.0
    assert eval_ramp(keys, 0.5) == 1.0
    assert len(sample_ramp(keys, 5)) == 5

    ora = tmp_path / "x.ora"
    ora.write_bytes(b"stub")
    r = open_ora(ora)
    assert r.status in ("blocked-by-tool", "ok")
