"""Genesis wave 790: resize_exact / peak_to_peak."""

from __future__ import annotations

import numpy as np
from PIL import Image
from utils.audio.peak_to_peak import peak_to_peak
from utils.generation.resize_exact import resize_exact


def test_wave790():
    assert resize_exact(Image.new("RGB", (10, 5)), (3, 7)).size == (3, 7)
    assert abs(peak_to_peak(np.array([-1.0, 2.0])) - 3.0) < 1e-6
