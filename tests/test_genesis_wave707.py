"""Genesis wave 707: bytes_per_second."""

from __future__ import annotations

from utils.audio.bytes_per_second import bytes_per_second


def test_bytes_per_second():
    assert bytes_per_second(sr=48000, channels=2, sample_width=2) == 192000
