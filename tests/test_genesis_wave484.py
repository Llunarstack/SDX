"""Genesis wave 484: semitone_ratio."""

from __future__ import annotations

from utils.audio.semitone_ratio import ratio_to_semitone, semitone_to_ratio


def test_semitone_ratio():
    assert abs(semitone_to_ratio(12.0) - 2.0) < 1e-9
    assert abs(ratio_to_semitone(2.0) - 12.0) < 1e-9
