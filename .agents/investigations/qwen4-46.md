# QWEN4-46 · What does reusing the start of a Qwen4 prompt save, and what do its copies cost?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, one conversation · **Opened.** 2026-12-24

## Reason

[Issue #94](https://github.com/ddonofrio/lwie/issues/94) lets a second turn start after the part that it shares with the first one. [The guide](../../modules/apple-m5-pro/qwen4/prefix-reuse.md) explains how.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A second turn repeats the first prompt and mostly its reply. Reading a prompt whole costs time for each of its tokens |
| Mechanism | Keys and values stay in place. A copy of the recurrent state, or the state itself, stands at the end of the shared part, so only the new tokens are read. Competing effect: each copy takes 66 MB, up to 39 expert slots, and a smaller store misses more experts |
| Prediction | The first token of a second turn takes the time of a prompt with the new tokens only, whatever the shared part is. Three copies take 116 to 117 of about 9,355 slots at an empty context and of about 8,506 at the full one, and the rate changes by less than the noise |
| Limit of the gain | The time of the shared tokens in a whole prompt |
| Control | The same second turn after an unrelated request, which reads it whole, and replies with `prefix_snapshots` at 0 |
| Inputs | The prompt of 32,000 tokens of [issue #42](https://github.com/ddonofrio/lwie/issues/42) and its first part of about 8,000 tokens. Its short prompts make no copy |
| Invariants | A request with a seed gives the reply of a fresh process. The footprint stays under 20.03 GB and swap does not grow |
| Falsifier | Generation with three copies is slower than without by more than the spread of the visits, or a resumed prompt changes a bit of a whole one |
| Measurement | Host time to the first token of the second turn, `cached_tokens`, time of whole prompts of about 4,000 and 32,000 tokens and rate of their replies of up to 1,024 tokens with 3 copies and with none, slots, footprint and swap. Each process has one number of copies, in the order 3003 0330, with the fan at its maximum and an accepted verdict of its own. Its first visit does not count. Equal seeds give both arms equal replies, so they differ in cost alone. Only if 3 copies lose do 1 and 2 follow. The time of a copy and of a return, against the time of the tokens that it saves, sets the distance between copies |
| Decision | The default number is the largest that costs generation nothing measurable, weighed against what each copy saves a second turn. If one copy already costs, a copy is allocated later, when a second prompt first needs it, and the runs repeat |

## Evidence

- Code: [the plan](../../modules/apple-m5-pro/qwen4/compute/src/prefix.rs), [the copies](../../modules/apple-m5-pro/qwen4/compute/src/engine/device/copy.rs) and [the conversation](../../modules/apple-m5-pro/qwen4/compute/src/speculation/conversation.rs)
- Runs: [the program](../../sdk/examples/turns.rs)
- On Linux, on a small made model in an emulator of the device, a resumed prompt leaves the bits of a whole one. The emulator serves missing experts through the host step, computes the matrix units in scalar code, and says nothing about time.
- The first such run found a fault outside this change: a routed expert that had just arrived from the SSD was multiplied in another order than a resident one, so a plain step gave other bits on a store that lacked it. The expert step of [issue #84](https://github.com/ddonofrio/lwie/issues/84) had already removed that difference, and this branch now holds it.
- On the Mac mini, on 2026-12-25, every device test passed in a tree that joins the open pull requests of the engine, at `128a75dc`, with the six of [`prefix`](../../modules/apple-m5-pro/qwen4/compute/tests/prefix.rs) among them. The prompt pass has had other kernels since, with which they pass in the emulator.
- **Missing.** Every measurement on the Mac mini, and the bit comparison on its GPU with the present kernels.

## History

- 2026-12-24 · Opened before the first run on the device.
- 2026-12-26 · The measurement follows the rule for a steady Mac, still before the first run. Copies stand at multiples of 64 tokens, with the new default form of the recurrent state. The run now also reads `prepare_ms` of a prompt of 100,000 tokens for [QWEN4-45](qwen4-45.md).

## Next step

Run the device tests, the bits of a resumed prompt on the real model past 2,051 tokens (`plain_step … resume`), the check of seeds and the two series on the Mac mini.
