# SDX v15 Genesis (Image Spine)

Executable visual intelligence for still images: shared world contracts, deterministic typography,
dependency-aware layers, and optional Blender geometric conditioning — built on top of existing
Blueprint, ObjectSpace, Style Genome, and TCIS code.

| Doc | Purpose |
|-----|---------|
| [AUDIT.md](AUDIT.md) | Phase 0 inventory: what exists vs Genesis proposals |
| [CONTRACTS.md](CONTRACTS.md) | WorldObject, LayerStack, Transaction, `.sdx` project schemas |
| [WORLD.md](WORLD.md) | World integration: IDs, `sdx.timeline.v1`, challenge F |
| [HISTORY.md](HISTORY.md) | Historical audit of releases and branches |
| [GENESIS_POC.md](GENESIS_POC.md) | Entity-token vs caption experiment protocol |
| [ROADMAP.md](ROADMAP.md) | Phase 0–2 commitments only |
| [INVENTORY.md](INVENTORY.md) | Living subsystem status table |
| [../v15/README.md](../v15/README.md) | V15 program vocabulary, capability inventory, audits |

**Status labels used everywhere:** implemented+tested · implemented-untrained · experimental · scaffold · missing · blocked-by-tool.

This is not a claim that SDX outperforms commercial image generators. Measure with `bench ablate`.

```bash
python -m scripts.tools genesis --help
python -m scripts.tools genesis scene-edit --out out/scene_edit   # integration challenge B, CPU, ~0.5 s
# PowerShell: pytest (Get-ChildItem tests/test_genesis*.py) -q
pytest tests/test_genesis*.py -q
```
