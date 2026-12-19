"""Subject emphasis tokens."""

from __future__ import annotations


def subject_tokens(subject: str, *, emphasis: str = "hero") -> str:
    s = str(subject).strip()
    e = str(emphasis).strip().lower()
    if e in {"background", "secondary"}:
        return f"{s} in the background, secondary presence"
    if e in {"detail", "macro"}:
        return f"detailed view of {s}, intimate focus"
    return f"hero {s} as primary subject, clear focal point"
