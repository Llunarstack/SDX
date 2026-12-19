"""Genesis wave 216: CFG sample with schedule."""

from __future__ import annotations

from training.audio_cfg_sample import smoke_cfg_sample


def test_smoke_cfg_sample():
    assert smoke_cfg_sample()["status"] == "scaffold-ok"
