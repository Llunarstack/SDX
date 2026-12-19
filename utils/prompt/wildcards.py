"""Dynamic prompts: ``{a|b|c}`` picks one option and ``__name__`` a random line of ``<wildcards dir>/name.txt``.

Neither syntax had a meaning in SDX prompts before: emphasis is ``(word)`` / ``[word]`` (``utils.prompt.text``),
``@artist`` and ``+block`` are the composer's, and no prompt stage emits braces or ``__name__`` tokens. A brace
group without a top-level ``|`` (NovelAI-style ``{{masterpiece}}``) and unbalanced braces stay literal text, so
prompts without the syntax come back unchanged.

Expansion runs in passes: each pass replaces every outermost choice group by one of its options and every
wildcard by one of its file's lines, without expanding what it inserted; the next pass does that. The result is
therefore free of the syntax (re-expanding it is a no-op, so child runs that receive it are unaffected), a name
can be built from choices (``__{red|blue}_colors__``), and a wildcard file that includes itself stops at
:data:`MAX_DEPTH` passes with an error instead of recursing forever.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from pathlib import Path

MAX_DEPTH = 8
# Exponential growth (a line holding several copies of its own wildcard) is cut off long before memory is.
_MAX_CHARS = 100_000
# The name may not start with "_", so emoticons such as ``^__^`` or ``=___=`` stay text; "." "/" "\" ":" are
# captured (not rejected by the pattern) so a name that points outside the directory gets a clear error.
_WILDCARD = re.compile(r"__(?!_)([\w./\\:-]+?)__")


def expand_dynamic_prompt(
    text: str, seed: int, wildcards_dir: str | Path | None = None, *, stream: str = "prompt"
) -> str:
    """Expand ``{a|b}`` choices and ``__name__`` wildcards in ``text`` with draws seeded by ``seed``.

    ``stream`` names an independent draw sequence (the sample path uses one for the prompt and one for the
    negative, so editing one never changes the other's picks). Wildcard files are UTF-8; blank lines and lines
    starting with ``#`` are skipped; ``__sub/name__`` reads ``sub/name.txt``.

    Raises:
        ValueError: a wildcard without ``wildcards_dir``, a name that resolves outside it, a missing or
            unreadable file or one without usable lines, nesting deeper than :data:`MAX_DEPTH`, or text that
            grows past 100,000 characters.
    """
    if "{" not in text and "__" not in text:
        return text
    rng = random.Random(f"sdx-dynamic-prompt:{stream}:{int(seed)}")
    root = Path(wildcards_dir).resolve() if wildcards_dir else None
    files: dict[str, list[str]] = {}

    def lines_for(name: str) -> list[str]:
        if name not in files:
            files[name] = _wildcard_lines(name, root)
        return files[name]

    for _ in range(MAX_DEPTH + 1):
        text, replaced = _expand_once(text, rng, lines_for)
        if not replaced:
            return text
        if len(text) > _MAX_CHARS:
            raise ValueError(f"dynamic prompt grew past {_MAX_CHARS} characters (a wildcard that repeats itself?)")
    raise ValueError(f"dynamic prompt nests deeper than {MAX_DEPTH} levels (a wildcard file that includes itself?)")


def _expand_once(text: str, rng: random.Random, lines_for: Callable[[str], list[str]]) -> tuple[str, int]:
    """One pass, left to right; returns the new text and how many groups or wildcards it replaced."""
    pairs = _brace_pairs(text)
    out: list[str] = []
    replaced = i = 0
    while i < len(text):
        close = pairs.get(i)
        if close is not None:
            options = _split_options(text[i + 1 : close])
            if len(options) > 1:
                out.append(rng.choice(options))
                replaced += 1
                i = close + 1
                continue
            # No top-level "|": the brace is literal and its inside is scanned like any other text.
        match = _WILDCARD.match(text, i)
        if match:
            out.append(rng.choice(lines_for(match[1])))
            replaced += 1
            i = match.end()
            continue
        out.append(text[i])
        i += 1
    return "".join(out), replaced


def _brace_pairs(text: str) -> dict[int, int]:
    """Index of each ``{`` -> index of its matching ``}``; unmatched braces are absent (they stay literal)."""
    stack: list[int] = []
    pairs: dict[int, int] = {}
    for i, ch in enumerate(text):
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            pairs[stack.pop()] = i
    return pairs


def _split_options(body: str) -> list[str]:
    """Split a group's body at its top-level ``|`` (the braces inside a matched pair are balanced)."""
    parts: list[str] = []
    depth = start = 0
    for i, ch in enumerate(body):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "|" and depth == 0:
            parts.append(body[start:i])
            start = i + 1
    parts.append(body[start:])
    return parts


def _wildcard_lines(name: str, root: Path | None) -> list[str]:
    if root is None:
        raise ValueError(f"the prompt uses wildcard __{name}__ but no wildcards directory is set (--wildcards-dir)")
    path = (root / f"{name}.txt").resolve()
    # resolve() also follows symlinks, so a link pointing out of the directory is refused like "..".
    if not path.is_relative_to(root):
        raise ValueError(f"wildcard __{name}__ resolves outside the wildcards directory {root}")
    if not path.is_file():
        raise ValueError(f"wildcard __{name}__: no file {path}")
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        raise ValueError(f"wildcard __{name}__: {path} is not UTF-8 text ({e.reason})") from None
    lines = [s for s in (line.strip() for line in raw.splitlines()) if s and not s.startswith("#")]
    if not lines:
        raise ValueError(f"wildcard __{name}__: {path} has no lines to pick (blank lines and # comments are skipped)")
    return lines
