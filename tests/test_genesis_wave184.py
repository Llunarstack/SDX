"""Genesis wave 184: AudioDiT checkpoint roundtrip."""

from __future__ import annotations

from pathlib import Path

from training.audio_checkpoint import smoke_roundtrip


def test_audio_ckpt(tmp_path: Path):
    report = smoke_roundtrip(tmp_path / "audio.pt")
    assert report["status"] == "ok"
