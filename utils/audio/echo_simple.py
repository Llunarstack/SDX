"""Echo = delay with feedback and mix."""

from __future__ import annotations

import numpy as np

from utils.audio.delay_simple import delay_simple


def echo_simple(
    x: np.ndarray,
    delay_samples: int,
    mix: float = 0.4,
    feedback: float = 0.35,
) -> np.ndarray:
    return delay_simple(x, delay_samples=delay_samples, mix=mix, feedback=feedback)
