"""Genesis wave 762: dtype_name / shape_of."""

from __future__ import annotations

import numpy as np
from utils.audio.dtype_name import dtype_name
from utils.audio.shape_of import shape_of


def test_dtype_shape():
    x = np.zeros((2, 8), dtype=np.float32)
    assert "float32" in dtype_name(x)
    assert shape_of(x) == (2, 8)
