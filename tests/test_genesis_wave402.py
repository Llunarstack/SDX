"""Genesis wave 402: n_channels."""

from __future__ import annotations

import numpy as np
from utils.audio.channels import n_channels


def test_n_channels():
    assert n_channels(np.zeros(8)) == 1
    assert n_channels(np.zeros((2, 8))) == 2
