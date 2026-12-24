# Score the Qwen4 reference against Splash on the real file

[Issue #48](https://github.com/ddonofrio/lwie/issues/48) ends with a run of the scalar reference on the real model. This change adds the script that runs and scores it, the figures and the test of what rounding alone changes.

## Result

[The report](../../benchmarks/results/qwen4-reference/README.md) has every figure. The f32 reference chooses Splash's first token at 95.80% and 96.02% of 4,096 positions, against the two captures of [issue #43](https://github.com/ddonofrio/lwie/issues/43). This passes the maintainer's mark of 94.51% and misses a plain 98%. [QWEN4-14](../investigations/qwen4-14.md) records the verdict.

## Decisions

- The reference is scored against both captures of Splash, because they differ from each other as much as each differs from the reference.
- [The script](../../benchmarks/reference_check.py) keeps one run's logits at a time. All eight runs together would need about 9 GB of disk.
- The bf16 and epsilon changes of the rounding test stay outside the library, as a diff next to the report. They answer one question and serve no later ticket.
- The reference keeps the original model's epsilon in the recurrent norm. Splash's value has no visible effect on the agreement.

## Validation

- `python -m unittest discover -s benchmarks/tests` covers the script with a stand-in for the reference.
- The script that ran on the Mac mini was the first version, at commit `e239bad`. The committed one makes the same comparisons, and also takes the texts and modes as options. It has only run with the stand-in.

## A fix carried along

Clippy 1.101 rejects a `then` with a plain value in [the routing library](../../modules/apple-m5-pro/qwen4/compute/src/routing/mod.rs), so it is now `then_some`. The result is the same. `./scripts/check` passes with Rust 1.101 on Linux.
