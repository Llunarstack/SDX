"""Genesis wave 807: save_rgb / cumprod / break_at / triple / count_tokens / roll."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from pipelines.video.break_at import break_at
from utils.audio.cumprod_signal import cumprod_signal
from utils.audio.roll_signal import roll_signal
from utils.generation.save_rgb import save_rgb
from utils.prompt.count_tokens import count_tokens
from utils.world.triple import triple


def test_wave807(tmp_path: Path):
    p = save_rgb(Image.new("RGB", (2, 2), (1, 2, 3)), tmp_path / "x.png")
    assert p.exists()
    assert cumprod_signal(np.array([1.0, 2.0, 3.0])).tolist() == [1.0, 2.0, 6.0]
    a, b = break_at([1, 2, 9, 3], lambda x: x == 9)
    assert a == [1, 2] and b == [9, 3]
    assert triple(2) == 6.0
    assert count_tokens(["a", "", "b"]) == 2
    assert roll_signal(np.array([1.0, 2.0, 3.0]), 1).tolist() == [3.0, 1.0, 2.0]
