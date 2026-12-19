"""Genesis wave 729: is_silent."""

from __future__ import annotations

import numpy as np
from utils.audio.is_silent import is_silent


def test_is_silent():
    assert is_silent(np.zeros(10)) is True
    assert is_silent(np.ones(10)) is False
