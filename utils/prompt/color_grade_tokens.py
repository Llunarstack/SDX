"""Color grade prompt tokens."""

from __future__ import annotations

_GRADES = {
    "teal-orange": "teal and orange color grade, complementary contrast",
    "bleach": "bleach bypass grade, desaturated punch",
    "pastel": "pastel color grade, soft low contrast",
    "noir": "monochrome noir grade, crushed blacks",
    "hdr": "HDR pop grade, vivid midtones",
}


def color_grade_tokens(look: str = "teal-orange") -> str:
    return _GRADES.get(str(look).strip().lower(), str(look))
