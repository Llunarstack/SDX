"""Inspect a MIDI file with Mido and pretty_midi when those optional packages are installed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def inspect_midi(path: Path) -> dict:
    report: dict = {"path": str(path), "mido": None, "pretty_midi": None}
    try:
        import mido

        mid = mido.MidiFile(path)
        report["mido"] = {"tracks": len(mid.tracks), "ticks_per_beat": mid.ticks_per_beat, "length_s": mid.length}
    except ImportError:
        report["mido"] = "not installed"
    except Exception as exc:
        report["mido"] = f"{type(exc).__name__}: {exc}"
    try:
        import pretty_midi

        pm = pretty_midi.PrettyMIDI(str(path))
        report["pretty_midi"] = {
            "instruments": len(pm.instruments),
            "notes": int(sum(len(inst.notes) for inst in pm.instruments)),
            "tempo_changes": int(len(pm.get_tempo_changes()[0])),
        }
    except ImportError:
        report["pretty_midi"] = "not installed"
    except Exception as exc:
        report["pretty_midi"] = f"{type(exc).__name__}: {exc}"
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("midi", type=Path)
    args = p.parse_args(argv)
    if not args.midi.is_file():
        raise SystemExit(f"missing MIDI file: {args.midi}")
    print(json.dumps(inspect_midi(args.midi), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
