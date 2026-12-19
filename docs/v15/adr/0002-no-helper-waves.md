# ADR 0002: No more disconnected helper waves

Date: 2026-12-19. Status: accepted.

## Context

About 1,100 helper modules and 869 wave test files were generated. Most are unreachable from
product entry points. Genesis inventory I+T labels overstated them as capabilities.

## Decision

Stop generating helper-wave modules. Measure wiring from entry points. Do not delete the existing
helpers without explicit approval. New code must be reachable from `train.py`, `sample.py`,
`scripts.tools`, or a documented harness.

## Consequences

Capability counts drop. The product surface becomes auditable. Consolidation is a later, approved
change.
