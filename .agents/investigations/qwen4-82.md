# QWEN4-82 · What makes a prompt chunk of 17 to 512 rows slow outside its routed experts?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 16 to 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #184](https://github.com/ddonofrio/lwie/issues/184). A follow-up turn of a chat adds 20 to 500 tokens, so most requests are short chunks. The forms of a prompt were chosen at 2,048 rows. [Issue #183](https://github.com/ddonofrio/lwie/issues/183) has the routed experts of the same chunks.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A chunk of 64 rows takes 226 ms and one of 2,048 rows takes 810. The device is busy for 103 ms of the 226. The router takes 29 ms from 64 to 1,024 rows, and the first product of the mixes 14 ms up to 256 |
| Mechanism | Two causes. A kernel with few groups leaves GPU cores idle, so its time stays flat as the rows fall. Below 512 rows the pass learns the experts of a block only when it reaches the block, and then waits for the SSD |
| Prediction | `parts-2` or `parts-4` takes 3 ms or more off a chunk of 64 rows. `room-4` or `room-8` takes 10 ms or more off a chunk of 64 rows whose experts are absent. *Estimates* |
| Control | `best`, in the same command order |
| Order, measurement | Whole prompts with `plain_step MODEL prompt`, 17 to 513 tokens, in mirrored visits. The last token is a plain step |
| Invariants | At 2,048 rows nothing changes. The limits of the tests stay. Parts add in another order, so their choice needs the fidelity gate |
| Falsifier | No size from 16 to 512 rows gains in the whole prompt |
| Decision | Open. Each form is on only at the sizes where the whole prompt gains |

## Forms

| Form | What it does | State |
| --- | --- | --- |
| `tiles-16` | The products take tiles of 16 rows | Timed: faster only at 16 rows |
| `tiles-32` | Tiles of 32 rows | Timed: 1 to 6 ms faster, which is about the noise |
| `tiles-64` | Tiles of 64 rows | Timed: slowest at every size |
| `parts-2` | Two SIMD groups share the inputs of the same outputs in the first product of a mix, and add their sums | 4 to 8 ms less until the first token at 17 to 257 tokens, level at 513 |
| `parts-4` | The same with four | 7 to 11 ms less at 17 to 257 tokens. At 17 and 129 tokens every visit chose another token than the control, where `parts-2` kept it. Not taken while `parts-2` has most of the gain |
| `room-8` | Rooms of 8 experts: fewer wait for each other, and less memory leaves the store | 7 to 22 ms less at 17 to 257 tokens, 8 ms more at 513 |
| `room-4`, `room-16` | Rooms of 4 and 16 | Slower than `room-8` from 65 to 257 tokens. At 513 tokens 55 ms more and 2 ms less |
| `prime-64` | The experts of the last 64 tokens stay in the store | Gains nothing within a prompt |
| `ahead` | The pass reads all absent experts of every block from its start, as it does from 512 rows | Loses at every size: about 1,000 experts read and 291 to 299 ms |
| Guessed reads | The pass starts to read the absent experts that recorded replies use most, a block after another, while the device computes. A block's routes then ask only for the rest | Not written. The timing through the servers comes first, because it shows how many experts a short prompt lacks in a store that has served replies |

## Evidence

LWIE alone on the Mac mini at `42195079`, medians of six visits in ms. The store had not seen the text, and the pass keeps no expert:

| Rows | Prompt | Device busy | Experts read |
| ---: | ---: | ---: | ---: |
| 16 | 113.6 | 56.4 | 148 |
| 32 | 162.4 | 74.1 | 267 |
| 64 | 226.1 | 103.1 | 420 |
| 128 | 275.4 | 126.2 | 559 |
| 256 | 336.1 | 170.7 | 650 |
| 512 | 297.6 | 238.8 | 1,062 |
| 1,024 | 427.9 | 406.1 | 1,124 |
| 2,048 | 809.9 | 780.6 | 1,218 |

From 512 rows the pass reads all absent experts ahead, and then 512 rows take less time than 256.

The store decides much of a short prompt. After plain steps over the same text it read 6 and 15 experts, and the prompt took 66 to 77 ms at 16 rows and 82 to 92 at 32. Plain steps alone take 193 and 386 ms there.

The forms on the Mac mini at `65f0e038`, with the router of [QWEN4-77](qwen4-77.md). Time until the first token, medians of six visits in ms, with the same number of absent experts for every form:

| Tokens | Experts read | Control | `parts-2` | `parts-4` | `room-4` | `room-8` | `room-16` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 143 | 126.9 | 120.0 | 116.0 | 119.5 | 119.7 | 122.6 |
| 33 | 263 | 169.9 | 164.8 | 161.7 | 157.7 | 157.6 | 164.3 |
| 65 | 412 | 218.7 | 213.8 | 210.6 | 204.9 | 203.6 | 215.3 |
| 129 | 551 | 277.1 | 269.3 | 269.4 | 259.7 | 255.1 | 264.4 |
| 257 | 637 | 332.2 | 327.7 | 325.5 | 316.6 | 314.0 | 319.9 |
| 513 | 1,064 | 315.0 | 315.5 | 314.3 | 369.7 | 322.5 | 313.3 |

Of the gain of `room-8`, 4 to 8 ms are memory that the pass neither takes nor gives back. With every expert in the store the control takes 76, 88, 102, 125 and 171 ms at 17 to 257 tokens (four visits), so the reads are most of a short prompt.

The rule in the code, `Few::BEST`: a prompt of up to 256 tokens takes `room-8` with `parts-2`, and longer ones keep their forms. The two are not timed together yet, and the sizes between 257 and 513 tokens are not timed.

## History

- 2026-12-25 · First timing by size, by stage and by tile height. Opened with parts and small rooms written and tested in the emulator, before their first run on the Mac.
- 2026-12-25 · The forms timed at 17 to 513 tokens. `room-8` and `parts-2` win up to 257 tokens, and the pass takes both by the length of the prompt. The fidelity gate is next.
