"""Genesis wave 472: hz_to_midi / midi_to_hz."""

from __future__ import annotations

from utils.audio.hz_to_midi import hz_to_midi
from utils.audio.midi_to_hz import midi_to_hz


def test_hz_midi_roundtrip():
    assert abs(hz_to_midi(440.0) - 69.0) < 1e-9
    assert abs(midi_to_hz(69.0) - 440.0) < 1e-9
