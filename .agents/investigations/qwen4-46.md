# QWEN4-46 · What does reusing the start of a Qwen4 prompt save, and what do its copies cost?

**Status.** Confirmed for the first token, with a cost in the rate · **Stage.** Validation · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, one conversation · **Opened.** 2026-12-24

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
- **On the Mac mini**, at `fe5e96c21`, all runs accepted by the testbed ([report](../../benchmarks/results/qwen4-prefix-reuse/README.md)):
  - A second turn of 32,220 tokens gives its first token after 0.259 s, against 11.296 s read whole. One of 4,994 tokens takes 0.211 s against 1.757
  - Three copies cost 0.5% of the generation rate at 32,033 tokens: 181.4 to 181.5 tokens/s in four processes, against 182.2 to 182.5. This **contradicts the prediction** of a change below the noise. At 4,805 tokens the ranges overlap
  - They take 96 and 116 slots, where the arithmetic gave 116 to 117
  - No bit of the real model differs in prompts of 9,000 and 32,000 tokens resumed at 14 places, 20 of 20 replies with a seed repeat, and all 34 device tests pass
- **Not measured.** Two copies, one copy past 32,033 tokens, other texts, and the distance of 256 tokens between copies.

## History

- 2026-12-24 · Opened before the first run on the device.
- 2026-12-26 · The measurement follows the rule for a steady Mac, still before the first run. Copies stand at multiples of 64 tokens, with the new default form of the recurrent state. The run now also reads `prepare_ms` of a prompt of 100,000 tokens for [QWEN4-45](qwen4-45.md).
- 2026-12-27 · Ran on the Mac mini. The reuse saves 11 s of a second turn at 32,000 tokens, and three copies cost 0.5% of the rate there.
- 2026-12-27 · One copy against none, on the smaller memory of [QWEN4-93](qwen4-93.md), with 50 of its 66 MB from what that form leaves unused: +0.12% and +0.16% of the rate at 4,037 and 32,033 tokens, inside the spread of equal processes. A run of 28 processes with zero to three copies on the memory before was stopped after five, one an arm, and decides nothing.
- 2026-12-28 · A second turn after a prompt of 4,000 tokens read the reply again in one of two visits: 0.49 s to the first token in place of 0.11. The reply had come back as text with one token fewer than the model wrote, so the prompt went back to the copy. Of 971 recorded replies of 1,024 tokens, 86 have a delivered piece that ends inside a token of their text, and 65 of those also give another number of tokens. The prompt now takes the held tokens where the text is the same. On the Mac mini, with the case forced, the second turn went from 0.487 to 0.105 s at 4,000 tokens and from 0.495 to 0.090 s at 32,000, one visit each ([figures](../../benchmarks/results/qwen4-prefix-reuse/README.md#a-reply-that-comes-back-as-other-tokens)).
- 2026-12-28 · In the repeat of the second turns one of twelve still took 0.485 s. The limit had cut its reply inside white space, which the template trims, so the prompt lacked bytes that the engine had read. Of 1,130 recorded replies cut at 1,024 tokens, 15 end so, each with one such token among those read. The loop now commits the rows of the last cycle when the reply ends, without these tokens. Applied to the recorded texts, the next prompt goes on from the held text in all 1,130. On the Mac mini, one visit each, the first token of such a second turn comes after 0.080 s in place of 0.409 at 4,213 tokens and after 0.097 in place of 0.280 at 32,000 ([report](../../benchmarks/results/qwen4-prefix-reuse/README.md#a-reply-that-was-cut-inside-white-space)).
- 2026-12-28 · In [long conversations beside Splash](../../benchmarks/results/qwen4-long-conversation/README.md) one of 28 follow-up turns found nothing to reuse: 126,151 tokens read whole, 44.67 s to the first token in place of 8.3. The code allows it when two things meet. An early reply came back in other tokens, which the prompt's count of one token fewer shows, and the end of the last reply differed. `take_tokens` then changed nothing, so prompt and text parted at the early reply, before the only copy. The record does not show why the end differed. The prompt now takes the held tokens up to the last place that both share, and a test holds this case. On the Mac mini, at `8dc9def8`, a second turn whose message changes after a reply in other tokens takes the same path, one visit each in processes that the testbed accepted. The first token came after 0.123 s in place of 11.345 at 33,216 tokens, and after 0.115 in place of 1.776 at 5,184. The 14 `prefix` tests pass. The turn of 126,151 tokens itself was not repeated.

## Decision

**One copy is on by default** (`prefix_snapshots` 1), the largest number that shows no loss of rate. It serves the two second turns that were timed. The falsifier holds for three copies at 32,000 tokens, so three stay a setting for conversations with tool calls or shared instructions.

To allocate a copy only at the second prompt, as the rule above says, would make that prompt read everything, which is the case that the reuse is for. A prompt makes only the copies that it has places for, and none under 256 tokens. The memory of one copy stays between prompts, because new memory took 4 to 6 ms before the first token.

## Next step

Keep the copies at the end of the instructions and of a far query in a file, so that they take no memory from the experts. Then time contexts of 100,000 tokens with one copy.
