"""MIDI note ↔ frequency helpers for Acoustic DNA scaffolds."""

from __future__ import annotations

import math


def midi_to_hz(midi: float, *, a4: float = 440.0) -> float:
    return float(a4 * (2.0 ** ((midi - 69.0) / 12.0)))


def hz_to_midi(hz: float, *, a4: float = 440.0) -> float:
    if hz <= 0:
        raise ValueError("hz must be positive")
    return float(69.0 + 12.0 * math.log2(hz / a4))


def nearest_note_name(hz: float, *, a4: float = 440.0) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    midi = int(round(hz_to_midi(hz, a4=a4)))
    name = names[midi % 12]
    octave = (midi // 12) - 1
    return f"{name}{octave}"
