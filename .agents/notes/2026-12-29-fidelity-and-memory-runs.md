# Prepare the last fidelity and memory runs

Date: 2026-12-29

Issues [#214](https://github.com/ddonofrio/lwie/issues/214), [#240](https://github.com/ddonofrio/lwie/issues/240), [#239](https://github.com/ddonofrio/lwie/issues/239), [#88](https://github.com/ddonofrio/lwie/issues/88) and [#159](https://github.com/ddonofrio/lwie/issues/159) each close with a measurement on the Mac mini. This change has the programs and the rules, and no result. No default changes.

- **`router_rounded` is back, off.** It is a switch on the reduced kernel of the router. [The rule for it and for `state_joined`](../../benchmarks/results/qwen4-long-context/README.md#state_joined-after-8000-tokens-and-router_rounded) stands before the run.
- **`forms.py pair` judges one form over any batches**, so the arm without a default form can be the base.
- **[stages.sh](../../benchmarks/results/qwen4-verify-pass/stages.sh)** looks for the stage that moves the first choices between passes of 1 and 8 rows.
- **`fp16_prompt_rounding_by_position_and_length`** reads the serial Qwen3.5 prompt once and compares every length with it.
- **`speculate --rests`** reads the process part of the memory plan and times the first steps after a rest. `speculate` now also accepts `--stream-embedding` and `--stream-draft`, which it documented and refused.

## Validation

The Rust code type-checks for Apple silicon on Linux, and the Python programs ran on made data. The kernel and the device tests have not run on a Mac.
