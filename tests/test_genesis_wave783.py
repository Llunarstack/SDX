"""Genesis wave 783: repeat_signal / repeat_each / memo0 / break / boxes / slice."""

from __future__ import annotations

import numpy as np
from pipelines.video.repeat_each import repeat_each
from utils.audio.repeat_signal import repeat_signal
from utils.audio.slice_audio import slice_audio
from utils.generation.landscape_box import landscape_box
from utils.generation.portrait_box import portrait_box
from utils.prompt.break_token import break_token
from utils.world.memo0 import memo0


def test_wave783():
    assert repeat_signal(np.array([1.0, 2.0]), 2).tolist() == [1.0, 2.0, 1.0, 2.0]
    assert repeat_each([1, 2], 2) == [1, 1, 2, 2]
    c = {"n": 0}

    def _f():
        c["n"] += 1
        return 7

    m = memo0(_f)
    assert m() == 7 and m() == 7 and c["n"] == 1
    assert break_token() == "BREAK"
    assert landscape_box((16, 9)) is True
    assert portrait_box((9, 16)) is True
    assert slice_audio(np.arange(5, dtype=np.float32), 1, 4).tolist() == [1.0, 2.0, 3.0]
