"""EcoCompute: read GPU power and utilization from NVML when the driver exposes them."""

from __future__ import annotations

from typing import Any


def energy_snapshot() -> dict[str, Any]:
    """One NVML sample. Missing NVML is reported, not treated as zero energy."""
    try:
        import pynvml
    except ImportError:
        return {"nvml": False, "reason": "nvidia-ml-py is not installed"}
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        power_mw = int(pynvml.nvmlDeviceGetPowerUsage(handle))
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        pynvml.nvmlShutdown()
        return {
            "nvml": True,
            "name": name,
            "power_w": power_mw / 1000.0,
            "gpu_util_pct": int(util.gpu),
            "memory_util_pct": int(util.memory),
        }
    except Exception as exc:
        return {"nvml": False, "reason": f"{type(exc).__name__}: {exc}"}
