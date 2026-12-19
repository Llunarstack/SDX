"""Mix two mono clips with per-clip dB gains."""

from __future__ import annotations

import numpy as np

from utils.audio.db_gain import apply_db_gain
from utils.audio.mix import mix_stems


def mix_db(a: np.ndarray, b: np.ndarray, *, gain_a_db: float = 0.0, gain_b_db: float = 0.0) -> np.ndarray:
    return mix_stems(
        [apply_db_gain(a, gain_a_db), apply_db_gain(b, gain_b_db)],
        normalize=False,
    )
