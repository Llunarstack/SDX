"""Genesis wave 480: cents_ratio."""

from __future__ import annotations

from utils.audio.cents_ratio import cents_to_ratio, ratio_to_cents


def test_cents_ratio():
    assert abs(cents_to_ratio(1200.0) - 2.0) < 1e-9
    assert abs(ratio_to_cents(2.0) - 1200.0) < 1e-9
