# Remaining roadmap

Date: 2026-12-19.

## Next (no new weights required)

1. Record the Genesis lab run when the GPU is free, without claiming natural-image transfer.
2. Creative Intent Graph consumption is on `sample.py` (`--apply-intent`, `--write-intent`, `--intent-json`). Questions print with `--ask-intent` and do not block generation.
3. Typed Flow runs from `python -m scripts.tools genesis flow`. Generate stays `needs-weights` until a local checkpoint file exists.
4. Run manifests record the resume checkpoint SHA-256.
5. Full CPU suite after the sampler and wiring fixes: 2,842 passed on 2026-12-19.

## Needs weights or a user-supplied checkpoint

Image/video/audio quality evals, ControlNet, edit models, identity adapters.

## Needs approval

Deleting helper modules, downloading large datasets, cloud training, pushing the branch.

## Research

Persistent world latents, causal editing, adapter synthesis: keep as experiments with the
Genesis lab protocol, not as product claims.
