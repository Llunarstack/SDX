# Research experiments (highest value first)

Date: 2026-12-19. None of these is claimed as novel without prior-art review in the frontier notes.

## E1 Entity tokens vs caption (Genesis lab)

- Hypothesis: persistent entity tokens beat a flat caption on one-object edits and view changes.
- Code: `pipelines/genesis_lab.py`. Protocol: [GENESIS_POC.md](../genesis/GENESIS_POC.md).
- Status: experimental, results not recorded.
- Success: GO / PROMISING / NO-GO rule already coded. A GO is not a natural-image claim.

## E2 Audio latent vs raw STFT

- Hypothesis: a small learned latent cuts tokens/sec enough for longer clips on 16 GB.
- Baseline: current AudioDiT STFT path.
- Status: not started. Needs a codec design and a tiny dataset, not a download of thousands of hours.

## E3 Reference property split

- Hypothesis: separate identity / style / structure strengths beat a single reference embedding.
- Baseline: current CLIP reference tokens on `sample.py`.
- Status: needs a trained SDX checkpoint to evaluate.

## E4 Skip unnecessary finishers

- Hypothesis: critics can skip face/hand/upscale passes when the image already passes.
- Baseline: always-on finishing flags.
- Status: quality loop exists; skip policy is not measured.
