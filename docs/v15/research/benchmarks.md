# Benchmark methodology (V15)

Date: 2026-12-19.

No GenEval, T2I-CompBench, VBench, or human-preference study was run in this pass. Those suites need
a trained checkpoint, a held-out prompt set, and in some cases a GPU that was reserved for other
work. Integrating a benchmark also requires a current licence check.

## What can be measured without a production checkpoint

- Unit and integration tests of samplers, schedules, checkpoint resume, and deterministic Genesis
  harnesses.
- Tiny e2e train/sample fixtures (`tests/test_e2e.py`).
- Genesis lab metrics once `python -m scripts.tools genesis lab` is actually run and the results
  appended to [GENESIS_POC.md](../../genesis/GENESIS_POC.md).

## Rules for later Arena work

- Pin checkpoint hash, seed, sampler, and step count.
- Separate optimisation prompts from evaluation prompts.
- Report negative results.
- Do not claim superiority over another system from cherry-picked images.
- Learned quality stays `needs-weights` until a checkpoint and a recorded eval exist.

Candidate public suites, pending licence verification: GenEval, T2I-CompBench, VBench, Eval3D.
