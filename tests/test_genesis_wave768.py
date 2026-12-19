"""Genesis wave 768: mode_of / is_mono / is_stereo."""

from __future__ import annotations

import numpy as np
from PIL import Image
from utils.audio.is_mono import is_mono
from utils.audio.is_stereo import is_stereo
from utils.generation.mode_of import mode_of


def test_mode_mono_stereo():
    assert mode_of(Image.new("L", (2, 2))) == "L"
    assert is_mono(np.zeros(4)) is True
    assert is_stereo(np.zeros((2, 4))) is True
