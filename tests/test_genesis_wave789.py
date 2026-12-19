"""Genesis wave 789: center_crop_audio / round_robin / eq / space_join."""

from __future__ import annotations

import numpy as np
from pipelines.video.round_robin import round_robin
from utils.audio.center_crop_audio import center_crop_audio
from utils.prompt.space_join import space_join
from utils.world.eq import eq


def test_wave789():
    y = center_crop_audio(np.arange(10, dtype=np.float32), 4)
    assert len(y) == 4
    assert round_robin([1, 2], [10, 20, 30]) == [1, 10, 2, 20, 30]
    assert eq(1, 1) is True
    assert space_join(["soft", "light"]) == "soft light"
