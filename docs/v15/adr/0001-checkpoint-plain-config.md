# ADR 0001: Pickle-free DiT checkpoints

Date: 2026-12-19. Status: accepted.

## Context

`train.py` saved a live `TrainConfig` and NumPy's RNG tuple. Both require pickle.
`weights_only=True` then fails, and loaders fell back to unrestricted unpickling.

## Decision

- Persist config with `to_plain_dict`.
- Persist NumPy RNG keys as a list of ints.
- Load with `weights_only=True` first.
- Fall back to pickle only for legacy files.
- Hydrate dict configs back to `TrainConfig` before `getattr`-based model build.

## Consequences

New checkpoints are safer to load. Old checkpoints still resume. Untrusted legacy `.pt` files
remain unsafe; do not load them from unknown sources.
