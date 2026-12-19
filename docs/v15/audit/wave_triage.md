# Wave triage: helper modules versus product wiring

Date: 2026-12-19. Status vocabulary: [README.md](../README.md).

## Measurement

[`module_wiring.json`](../module_wiring.json) is an AST import-graph BFS from `train.py`, `sample.py`,
`inference.py`, `demo.py`, `scripts.tools.*`, and top-level `pipelines.<pkg>` modules. Tests are excluded.
Reachable means an import path exists. It does not prove the module runs.

| Area | Modules | Reachable from entry | Unreachable | Reachable % |
|---|---:|---:|---:|---:|
| `utils.generation` | 429 | 48 | 381 | 11.2 |
| `utils.audio` | 286 | 4 | 282 | 1.4 |
| `utils.prompt` | 151 | 20 | 131 | 13.2 |
| `utils.world` | 287 | 14 | 273 | 4.9 |
| `utils.agentic` | 62 | 4 | 58 | 6.5 |
| `pipelines.video` | 208 | 12 | 196 | 5.8 |

**1,321** modules in those six areas are unreachable from product entry points. An earlier scan that asked
"imported by any non-test file" reported nearly 100% wired, because helpers import each other. That scan is
not evidence of a capability.

`tests/test_genesis_wave*.py` holds on the order of 869 of ~913 `tests/test_*.py` files. The full CPU suite
collects on the order of 2,800 tests (parametrize expands the ~40 product files); as of 2026-12-19:
**2,846 passed, 3 deselected**. Wave tests can pass while the helper remains disconnected from
`sample.py` / `train.py`. Do not use total pass count as a product capability metric.

## Classification

The unreachable helpers are `redundant` as product capabilities. Some implement real CPU image/audio math
(blend modes, IoU, fades). That math is still not a generative capability, and duplicating it across waves
adds maintenance cost.

[`docs/genesis/INVENTORY.md`](../../genesis/INVENTORY.md) still lists many of these as I+T. Prefer
[`capabilities.json`](../capabilities.json).

## Decision

Do not add more helper-wave modules. Do not delete the existing helpers without explicit approval
(PROGRESS decision D3). Consolidation, if approved later, should keep one tested implementation of each
useful CPU primitive and wire it from an entry point or a documented harness such as
`pipelines/scene_edit.py`.

## Highest-leverage follow-up

Wire existing product modules (PromptStack, RAG, ControlNet, quality loop, WorldIR, typography, layers)
more tightly. Adding another 10-line helper does not move any V15 subsystem.
