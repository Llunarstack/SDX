# Security notes

Date: 2026-12-19.

- Child-safety: `utils/safety/minor_guard.py` on the scrape path; no bypass.
- Checkpoints: new files load with `weights_only=True`; legacy pickle fallback documented in
  [ADR 0001](adr/0001-checkpoint-plain-config.md).
- Do not unpickle project files. `.sdx` v0 is JSON + images.
- Do not execute imported Comfy graphs or generated Python.
- Path sandbox helpers exist (`utils/world/path_sandbox.py`) but most helpers in `utils/world`
  are unreachable; product CLIs still need continued path review.
- Scratch under `docs/v15/_work` is not a runtime surface.
- No credentials belong in the tree.

This is not a penetration test.
