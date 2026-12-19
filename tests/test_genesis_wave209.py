"""Genesis wave 209: MIDI/Hz notes."""

from __future__ import annotations

from utils.audio.hz_note import hz_to_midi, midi_to_hz, nearest_note_name


def test_hz_note():
    assert abs(midi_to_hz(69) - 440.0) < 1e-6
    assert abs(hz_to_midi(440.0) - 69.0) < 1e-6
    assert nearest_note_name(440.0) == "A4"
