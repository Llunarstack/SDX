"""Compare the optional Julia cosine beta schedule with the Python IDDPM schedule."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from diffusion.schedules import _squared_cosine_betas_numpy as cosine_beta_schedule

_JULIA = Path(__file__).resolve().parents[2] / "research" / "julia" / "cosine_betas.jl"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=32)
    args = p.parse_args(argv)
    py = np.asarray(cosine_beta_schedule(args.steps), dtype=np.float64)
    local_julia = Path.home() / "AppData/Local/Programs/Julia-1.13.5/bin/julia.exe"
    exe = shutil.which("julia") or (str(local_julia) if local_julia.is_file() else "")
    if not exe:
        print("julia not installed; python schedule only")
        print(" ".join(f"{v:.6g}" for v in py[:8]))
        return 0
    proc = subprocess.run([exe, str(_JULIA), str(args.steps)], capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        print(proc.stderr or proc.stdout, file=sys.stderr)
        return proc.returncode or 1
    jl = np.asarray([float(line) for line in proc.stdout.splitlines() if line.strip()], dtype=np.float64)
    if jl.shape != py.shape:
        print(f"length mismatch julia={jl.shape} python={py.shape}", file=sys.stderr)
        return 1
    err = float(np.max(np.abs(jl - py)))
    print(f"steps={args.steps} max_abs_err={err:.6g}")
    return 0 if err < 1e-5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
