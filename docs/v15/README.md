# SDX V15 program documents

Working documents for the V15 master directive: audit, research, architecture decisions, the capability
inventory and the roadmap. Start with [PROGRESS.md](PROGRESS.md), the resume point.

These documents describe the code as it is. They do not claim that SDX outperforms any other system.
No trained checkpoints are in the tree, so no learned capability is `validated` here.

## Capability status vocabulary

Every inventory entry, audit table and roadmap item uses exactly these labels.

| Status | Meaning |
|---|---|
| `validated` | Implemented, with tests or measurements that would fail if it broke. A learned capability needs a measured evaluation of a trained checkpoint to qualify |
| `unvalidated` | Implemented and wired, but its behaviour is not meaningfully tested |
| `partial` | Only part of the described behaviour exists |
| `infrastructure-only` | Schemas, flags or plumbing exist; the capability itself does not |
| `needs-weights` | The code path exists but needs trained or pretrained weights that are not present |
| `experimental` | Research code not wired into a product path |
| `missing` | Not present |
| `redundant` | Duplicates another implementation |
| `deprecated` | Superseded and kept only for compatibility |
| `broken` | Fails when exercised |

`docs/genesis/` predates this vocabulary and uses I+T / I-U / Exp / Scaffold / Missing / Blocked. Its "I+T"
counts many helper modules that only their own tests import. Prefer the V15 labels.

## Layout

| Path | Contents |
|---|---|
| [PROGRESS.md](PROGRESS.md) | Journal: baseline, decisions, waves, log |
| `capabilities.json` | Machine-readable capability inventory (merged from the audits) |
| `module_wiring.json` | Per-module wiring classification (entry / library / test-only / orphan) and duplicate clusters |
| `audit/` | Audit reports: image core, academy (training/data), modalities, creative intelligence, wave triage, guardian (security/licensing), velocity (performance) |
| `research/` | Frontier image/video and audio/3D research, community workflow catalog, benchmark methodology |
| [architecture.md](architecture.md) | Logical subsystems mapped onto existing packages |
| [missing.md](missing.md) | Missing capability analysis |
| [roadmap.md](roadmap.md) | Remaining work |
| [adr/](adr/0001-checkpoint-plain-config.md) | Architecture decision records |
| [known_limitations.md](known_limitations.md) | Current product and research limits |
| [security.md](security.md) | Security notes for this pass |
| [licensing.md](licensing.md) | Licence inventory |
| [dependencies.md](dependencies.md) | Dependency inventory |
| [experiments.md](experiments.md) | Highest-value research experiments |
