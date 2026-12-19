"""Human-readable byte sizes for QC reports."""

from __future__ import annotations


def format_bytes(n: int) -> str:
    n = max(0, int(n))
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(n)
    for u in units:
        if size < 1024 or u == units[-1]:
            if u == "B":
                return f"{int(size)} {u}"
            return f"{size:.1f} {u}"
        size /= 1024.0
    return f"{n} B"
