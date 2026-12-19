"""Subject scale / size relationship prompt tokens."""

from __future__ import annotations


def scale_tokens(*, kind: str = "human") -> str:
    k = str(kind).strip().lower()
    if k in {"epic", "vast"}:
        return "epic scale, vast environment dwarfing the subject"
    if k in {"macro", "tiny"}:
        return "macro scale, tiny subject, immense surrounding detail"
    return "human scale, relatable proportions"
