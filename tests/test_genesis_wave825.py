"""Genesis wave 825: contains, score_normalize01, luma_kurtosis, mono_to_stereo."""

from __future__ import annotations

import numpy as np
from PIL import Image
from utils.agentic.score_normalize01 import score_normalize01
from utils.audio.mono_to_stereo import mono_to_stereo
from utils.generation.luma_kurtosis import luma_kurtosis
from utils.prompt.contains_token import contains_token


def test_wave825():
    assert contains_token(["a", "b"], "b")
    assert not contains_token(["a"], "z")
    assert score_normalize01([2.0, 4.0, 6.0]) == [0.0, 0.5, 1.0]
    flat = Image.new("RGB", (4, 4), (8, 8, 8))
    assert isinstance(luma_kurtosis(flat), float)
    st = mono_to_stereo(np.array([0.25, -0.5], dtype=np.float32))
    assert st.shape == (2, 2)
    assert abs(float(st[0, 0]) - float(st[1, 0])) < 1e-12
