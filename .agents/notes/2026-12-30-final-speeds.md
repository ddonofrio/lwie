# State which speeds are final

## Problem

The [benchmark guide](../../benchmarks/README.md) and the [results index](../../benchmarks/results/README.md) still said "Speed is being measured again". The two series of the beta are complete and their reports are closed.

## Change

- Both pages name the two closed reports, and the index says which other speeds are provisional and why.
- The heading is now "Which speeds are final". An explicit anchor keeps the old address, which dozens of pages use.
- The [documentation check](../../scripts/check_docs.py) accepts an explicit `<a id="..."></a>` anchor as the target of a link.

## Validation

`scripts/check_docs.py` and its tests passed, with a new test for the explicit anchor. No figure changed and nothing was measured.
