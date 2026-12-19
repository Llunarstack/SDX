"""Genesis wave 594: crest_db."""

from __future__ import annotations

import numpy as np
from utils.audio.crest_db import crest_db


def test_crest_db():
    x = np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float32)
    assert crest_db(x) > 0.0
