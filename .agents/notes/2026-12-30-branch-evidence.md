# Keep the evidence of old branches in the repository

## Problem

The branches of finished work are deleted before the beta is published. Some records stood only on them, and [QWEN4-96](../investigations/qwen4-96.md) and [QWEN4-73](../investigations/qwen4-73.md) linked to two of them.

## Change

- [QWEN4-104](../investigations/qwen4-104.md) is the entry about overlapping the chunks of a Qwen4 prompt, with its times. Its branch called it QWEN4-80.
- [QWEN4-76](../investigations/qwen4-76.md) has the device check of the three prompt defaults of 26 December.
- [The program of QWEN4-73](../../benchmarks/results/qwen4-dense-heads/README.md) is kept as a change to `e6146c74`.
- QWEN4-96 links to the memory study in `main`.
- [QWEN4-10](../investigations/qwen4-10.md) names the commit of the first Qwen4 design in place of its branch.
- QWEN4-71, QWEN4-73 and QWEN4-104 say which of their commits are no longer on a branch.

## Validation

`python3 -B scripts/check_docs.py` passed, and `heads.diff` applies to `e6146c74` and gives the files of `958f0dca`. No code of the engine changes, and nothing was measured again.

## Open

Three links in the journal and the notes still named a working branch. Since 31 December 2026 its records are on the permanent branch [`benchmark-raw-data`](https://github.com/ddonofrio/lwie/tree/benchmark-raw-data), and the links name that one.
