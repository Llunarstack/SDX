"""Run the controlled CPU impact synchrony experiment from a JSON config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.impact_sync import Experiment, run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("examples/impact_sync.json"))
    p.add_argument("--report", type=Path, help="Save full JSON including recipes to a new file")
    args = p.parse_args(argv)
    if args.report and args.report.exists():
        p.error(f"report already exists: {args.report}")
    try:
        cfg = Experiment(**json.loads(args.config.read_text(encoding="utf-8")))
        report = run(cfg)
    except (ValueError, TypeError, OSError) as err:
        p.error(str(err))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report["results"], indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
