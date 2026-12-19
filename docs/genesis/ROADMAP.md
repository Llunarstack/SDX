# SDX Genesis Roadmap (Phase 0–2 only)

Later version names (Cortex / Muse / Horizon / Evolution) are research themes, not release commitments.

## Phase 0 — Audit and contracts

- [x] Repository inventory with honest status labels ([AUDIT.md](AUDIT.md))
- [x] Shared schemas ([CONTRACTS.md](CONTRACTS.md), `utils/world/`)
- [x] Baseline `pytest` green for new modules (`tests/test_genesis_spine.py`)

## Phase 1 — Image spine (this execution)

1. [x] **Surface Typography Engine** — `utils/generation/typography.py`
2. [x] **Neural Layer Engine v0** — `utils/generation/layers.py`
3. [x] **Blender adapter** — `utils/tools/blender_adapter.py` (synthetic fallback when missing)
4. [x] **Genesis ops dispatcher** — `utils/generation/genesis_ops.py` + honest `--genesis-ops` help
5. [x] **CLI wiring** — `sample.py` flags + `python -m scripts.tools genesis`

Success criteria:

- [x] CPU unit tests for schemas, typography, layers, transactions
- [x] Blender path degrades cleanly when Blender is absent (`blocked-by-tool`)
- [x] No fabricated benchmark wins

## Phase 2 — Harden and measure (in progress)

- [x] ORA export (`utils/generation/export_ora.py`, `genesis ora`)
- [x] Layer regen argv via ObjectSpace (`layer_regen_command`, `genesis regen`)
- [x] Contact shadows (deterministic) + refresh on layer move
- [x] Blueprint → WorldIR + Visual Proof checklist (`utils/world/compiler.py`)
- [x] HVE tool router (`utils/tools/hve.py`)
- [x] Spatially adaptive denoise hook (`--adaptive-denoise`, not part of the 100 ideas)
- [x] Counterfactual curriculum scaffold (`data/counterfactual.py`)
- [ ] `bench ablate` variants for typography + control conditioning (needs trained ckpt)
- [x] PSD export (minimal multi-layer writer — use ORA for full editor round-trips)
- [ ] Photopea/Krita live automation (documented as optional/external)
- [x] Integration challenge B (§54): one world state drives image, geometry, audio and frames; a move
  re-renders only its dependents, inside a transaction that commits only when measured checks pass and
  the update matches a full re-render (`pipelines/scene_edit.py`, `genesis scene-edit`). Deterministic renderer.
- [x] Integration challenge F (§54): drop two balls, change one cause of one ball (height, restitution,
  material or release time) and commit the counterfactual only if every change lies in that cause's future:
  earlier frames and samples byte-identical, the other ball and the backdrop untouched, contacts seen in the
  frames and onsets heard in the stems matching the physics (`pipelines/counterfactual_event.py`,
  `genesis counterfactual-event`). Deterministic harness, not a learned model.

## Wave 3–4 (landed as scaffolds / I+T CPU modules)

- Visual backtracking (localized latent rewind)
- Style DNA / Motion DNA / Acoustic DNA / Object DNA
- Video temporal conservation memory
- AudioDiT forward scaffold (**untrained**)
- Generative immune heuristics
- Causal event graph ↔ timeline
- Thought tokens, constraints, multi-hypothesis pool
- Geometry op programs, brushstroke sequences, curriculum lessons
- Edit conservation measurement

## Explicitly deferred

- Differentiable Visual Compiler jointly trained with DiT
- Trained AudioDiT / full NWOS product
- Autonomous architecture laboratory
- Style marketplace / Creative Muse stack as product claims
