# Read the scores of every token in the Qwen3.5 module

## Problem

The chat route and the statistics of [token scores](2026-12-31-token-scores.md) were ready, and no module read the scores on the device. [SIGNAL-01](../investigations/signal-01.md) needs them for the tokens that the model writes and for those that it reads.

**This code was written on Linux. It has not been linked or run on an Apple M5 Pro yet.**

## Change

- `NativeModel::scores` in [the compute library](../../modules/apple-m5-pro/qwen3.5/compute/src/native_sampling.rs) returns the exact raw score of every token at the current position. It runs the device step of `every_score`, which moved into a function that both call. No kernel, buffer or setting is new.
- [The module](../../modules/apple-m5-pro/qwen3.5/plugin/README.md#token-scores) lists `token-scores`, which closes the open point of the earlier note. `State::run_scored` serves a request that asks: without drafts, with one row per generated token, and one plain step and row per read token.
- A request that does not ask runs the statements that it ran before, after one look at its fields.

## Decisions

- **A branch instead of conditions in the loops.** The two loops of ordinary requests keep every line.
- **An asking request writes without drafts, also when it asks for the read tokens alone.** One path is simpler, and the replies are meant to be the same.
- **The prompt is read from position zero.** A copy of a prefix holds state and no scores. The sampler and the rule are set aside meanwhile, so that no draw happens and a rule starts with the reply.

## Validation

On x86 Linux, with a stand-in for `xcrun`, the compute library with its tests and the plugin passed the type check for `aarch64-apple-darwin`, and the plugin passed Clippy. The real `metal.rs` also ran against a made-up language model in place of the compute library: [the SDK check](../../sdk/examples/token_scores.rs) passed with and without a head, and found a wrong row, a row that changed the reply and a request that kept memory when each was put in. This shows the logic of the plugin and of the check. It says nothing about the values or the speed on the device.

**Open:** the build, every device check, the tolerance between generated and read values, and the time of ordinary requests. [The runbook](../investigations/signal-01/device-runbook.md) has the commands.
