"""Hardware-aware backend detection for optional SDX accelerators."""

from .fluxcore import backend_report, select_backend

__all__ = ["backend_report", "select_backend"]
