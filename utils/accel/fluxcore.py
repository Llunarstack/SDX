"""FluxCore: pick an available execution backend without claiming a speedup.

Train and sample stay on PyTorch. This module only reports which optional
backends loaded on this machine (Triton, native C/C++/CUDA/Rust/Go/Zig, HLSL,
Slang, Julia) so callers can choose a fallback deliberately.
"""

from __future__ import annotations

import shutil
from typing import Any


def _which(name: str) -> str | None:
    return shutil.which(name)


def _julia_exe() -> str | None:
    from pathlib import Path

    local = Path.home() / "AppData/Local/Programs/Julia-1.13.5/bin/julia.exe"
    return str(local) if local.is_file() else None


def _gfortran_exe() -> str | None:
    from pathlib import Path

    local = (
        Path.home()
        / "AppData/Local/Microsoft/WinGet/Packages"
        / "BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe"
        / "mingw64/bin/gfortran.exe"
    )
    return str(local) if local.is_file() else None


def _csharp_exe() -> str | None:
    from pathlib import Path

    exe = Path(__file__).resolve().parents[2] / "native/csharp/sdx-env/bin/Release/net9.0/sdx-env.exe"
    return str(exe) if exe.is_file() else None


def backend_report() -> dict[str, Any]:
    """Capability snapshot. Missing tools are reported as unavailable, not errors."""
    report: dict[str, Any] = {
        "python": True,
        "triton": False,
        "sdx_cpu": False,
        "sdx_c": False,
        "sdx_cuda": False,
        "sdx_rs": False,
        "sdx_hlsl": False,
        "go_manifest": False,
        "zig_linecrc": False,
        "julia": bool(_which("julia") or _julia_exe()),
        "fortran": bool(_which("gfortran") or _gfortran_exe()),
        "slang": False,
        "dxc": bool(_which("dxc")),
        "csharp": bool(_which("dotnet") or _csharp_exe()),
    }
    try:
        from models.triton_ops import triton_available

        report["triton"] = bool(triton_available())
    except Exception as exc:
        report["triton_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import utils.native  # noqa: F401
        from sdx_native.ffi import cpu_available, cuda_available, rust_available
        from sdx_native.native_tools import go_sdx_manifest_exe, zig_linecrc_exe

        report["sdx_cpu"] = bool(cpu_available())
        report["sdx_cuda"] = bool(cuda_available())
        report["sdx_rs"] = bool(rust_available())
        report["go_manifest"] = go_sdx_manifest_exe() is not None
        report["zig_linecrc"] = zig_linecrc_exe() is not None
    except Exception as exc:
        report["native_error"] = f"{type(exc).__name__}: {exc}"
    try:
        from sdx_native.native_tools import shared_library_path

        report["sdx_c"] = shared_library_path("sdx_c") is not None
        report["sdx_hlsl"] = shared_library_path("sdx_hlsl") is not None
    except Exception:
        pass
    try:
        import slangpy  # noqa: F401

        report["slang"] = True
    except Exception:
        report["slang"] = False
    try:
        from utils.accel.slang_ops import slang_add

        probe = slang_add([1.0, 2.0], [3.0, 4.0])
        report["slang_kernel"] = probe is not None
    except Exception:
        report["slang_kernel"] = False
    return report


def select_backend(kind: str) -> str:
    """Return the backend name that will actually run for ``kind``.

    ``kind`` is ``norm``, ``q_sample``, ``fingerprint``, or ``composite``.
    """
    report = backend_report()
    if kind in {"norm", "q_sample"} and report.get("triton"):
        return "triton"
    if kind == "fingerprint" and (report.get("zig_linecrc") or report.get("sdx_rs")):
        return "native"
    if kind == "composite" and report.get("sdx_hlsl"):
        return "hlsl"
    return "python"
