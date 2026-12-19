"""Compare the optional Fortran cosine beta schedule with the Python IDDPM schedule."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from diffusion.schedules import _squared_cosine_betas_numpy as cosine_beta_schedule

_SRC = Path(__file__).resolve().parents[2] / "research" / "fortran" / "cosine_betas.f90"
_WINLIBS = (
    Path.home()
    / "AppData/Local/Microsoft/WinGet/Packages"
    / "BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe"
    / "mingw64/bin/gfortran.exe"
)


def gfortran_exe() -> str:
    found = shutil.which("gfortran") or shutil.which("x86_64-w64-mingw32-gfortran")
    if found:
        return found
    return str(_WINLIBS) if _WINLIBS.is_file() else ""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=32)
    args = p.parse_args(argv)
    py = np.asarray(cosine_beta_schedule(args.steps), dtype=np.float64)
    exe = gfortran_exe()
    if not exe:
        print("gfortran not installed; python schedule only")
        print(" ".join(f"{v:.6g}" for v in py[:8]))
        return 0
    out = Path(__file__).resolve().parents[2] / "research" / "fortran" / "cosine_betas.exe"
    build = subprocess.run([exe, "-O2", "-o", str(out), str(_SRC)], capture_output=True, text=True, timeout=120)
    if build.returncode != 0:
        print(build.stderr or build.stdout, file=sys.stderr)
        return build.returncode or 1
    proc = subprocess.run([str(out), str(args.steps)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        print(proc.stderr or proc.stdout, file=sys.stderr)
        return proc.returncode or 1
    ft = np.asarray([float(line) for line in proc.stdout.splitlines() if line.strip()], dtype=np.float64)
    if ft.shape != py.shape:
        print(f"length mismatch fortran={ft.shape} python={py.shape}", file=sys.stderr)
        return 1
    err = float(np.max(np.abs(ft - py)))
    print(f"steps={args.steps} max_abs_err={err:.6g}")
    return 0 if err < 1e-5 else 1


if __name__ == "__main__":
    raise SystemExit(main())
