"""Light-touch artist/style influence tokens (generic, not copyrighted works)."""

from __future__ import annotations

_STYLES = {
    "impressionist": "impressionist brushwork, broken color, plein-air light",
    "noir-photo": "high-contrast black and white photography, deep shadows",
    "anime": "clean anime linework, cel shading, expressive eyes",
    "concept-art": "concept art presentation, paintover finish, readable silhouette",
}


def artist_tokens(style: str = "concept-art") -> str:
    return _STYLES.get(str(style).strip().lower(), str(style))
