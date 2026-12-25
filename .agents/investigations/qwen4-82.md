# QWEN4-82 · What makes a prompt chunk of 17 to 512 rows slow outside its routed experts?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 16 to 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #184](https://github.com/ddonofrio/lwie/issues/184). A follow-up turn of a chat adds 20 to 500 tokens, so most requests are short chunks. The forms of a prompt were chosen at 2,048 rows. [QWEN4-81](qwen4-81.md) has the routed experts of the same chunks.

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
| Decision | `room-8` with `parts-2` up to 511 tokens, off above. The other forms stay out |

## Forms

| Form | What it does | State |
| --- | --- | --- |
| `tiles-16` | The products take tiles of 16 rows. The code of the three tiles is at `dc438edb` | Timed: faster only at 16 rows |
| `tiles-32` | Tiles of 32 rows | Timed: 1 to 6 ms faster, which is about the noise |
| `tiles-64` | Tiles of 64 rows | Timed: slowest at every size |
| `parts-2` | Two SIMD groups share the inputs of the same outputs in the first product of a mix, and add their sums | 4 to 8 ms less until the first token at 17 to 257 tokens, level at 513 |
| `parts-4` | The same with four | 7 to 11 ms less at 17 to 257 tokens. At 17 and 129 tokens every visit chose another token than the control, where `parts-2` kept it. Not taken while `parts-2` has most of the gain |
| `room-8` | Rooms of 8 experts: fewer wait for each other, and less memory leaves the store | 7 to 22 ms less at 17 to 257 tokens, 8 ms more at 513 |
| `room-4`, `room-16` | Rooms of 4 and 16 | Slower than `room-8` from 65 to 257 tokens. At 513 tokens 55 ms more and 2 ms less |
| `prime-64` | The experts of the last 64 tokens stay in the store | Gains nothing within a prompt |
| `ahead` | The pass reads all absent experts of every block from its start, as it does from 512 rows | Loses at every size: about 1,000 experts read and 291 to 299 ms |
| Guessed reads | The pass starts to read the absent experts that recorded replies use most, a block after another, while the device computes. A block's routes then ask only for the rest | Not written. The servers do not count the experts that a prompt reads, so what it can gain in use is not known |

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

Both forms together (`few-all`) at `dc438edb`, medians of six visits in ms until the first token. The cold store had not seen the text. The warm one had, and it kept the experts of the last 64 tokens. Every arm chose the same tokens as the control:

| Tokens | Control, cold | Both, cold | Control, warm | Both, warm | Experts read, cold and warm |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 127.7 | 114.9 | | | 143 |
| 65 | 226.3 | 204.1 | 104.3 | 90.9 | 430, 0 |
| 129 | 279.1 | 252.5 | 128.5 | 115.1 | 562, 0 |
| 257 | 338.3 | 311.4 | 184.0 | 172.2 | 652, 67 |
| 385 | 375.8 | 354.7 | 230.2 | 219.8 | 683, 99 |
| 513 | 315.9 | 323.7 | 310.8 | 322.6 | 1,064, 1,024 |
| 1,025 | 488.3 | 492.7 | 490.1 | 512.5 | 1,127, 1,071 |

A third run at `98d91eda` with a change that these two arms do not use placed the limit. At 449 tokens both forms take 399.8 and not 422.7 ms from a cold store, and 270.5 and not 285.8 from one that lacked 346 of the experts.

The rule in the code, `Few::BEST`: a prompt of up to 511 tokens takes both, and longer ones keep their forms. The pass gets one token less than the prompt, because the last one is a plain step. Below 512 rows the pass waits for the routes of each block, which is where small rooms pay. From 512 (`ahead_from`) it reads every absent expert ahead, and both forms lose. A run at `2e3734e5`, with the attention of [QWEN4-84](qwen4-84.md) in main, shows that step and not a slope. Medians of six visits in ms until the first token:

| Tokens | Control, cold | Both, cold | Control, warm | Both, warm |
| ---: | ---: | ---: | ---: | ---: |
| 65 | 228.7 | 215.5 | 105.2 | 91.5 |
| 129 | 276.3 | 254.8 | 126.1 | 112.6 |
| 449 | 417.1 | 400.9 | 260.4 | 244.0 |
| 481 | 421.5 | 402.9 | 259.1 | 243.3 |
| 511 | 428.1 | 415.2 | 267.7 | 254.3 |

In this run both forms chose another first token than the control at 129 tokens, in every visit and with either store. At the other four lengths the tokens were the same. The shared product rounds otherwise, which can turn a choice between near equals. The fidelity gate below measures how often.

The fidelity gate by the prompt route, with both forms at every length (`few-all`), agrees at `dc438edb` with Splash on 95.39% of first choices and 96.16% of the odds. The marks are 94.51% and 95.07%, so it passes. It ran before the attention of QWEN4-84. The peak footprint is 18.77 GB and swap stayed flat.

A gate with the attention of QWEN4-84 and both forms at every length, at `218229de`: 95.92% and 96.21%, passes, peak footprint 18.79 GB.

At 129 tokens the two tokens of the changed choice score as follows. The rooms change no figure, so the shared product alone moves them. `first` runs the mixes without it, and it chooses 864 too. The last row of the pass is no farther from that of the plain steps with the change than without: 2.68e6 against 2.93e6 of 2^-24 at 128 tokens, 1.39e6 against 1.51e6 at 448.

| Route or form | 34237 | 864 | 18082 |
| --- | ---: | ---: | ---: |
| Plain steps | 10.913 | 10.486 | 10.321 |
| Control | 11.014 | 10.660 | 10.403 |
| Both forms, `parts-2` | 10.099 | 10.822 | 10.254 |
| `first`, the forms before issues 169 to 175 | 10.847 | 10.914 | 10.157 |

Rounding starts the difference and near-equal experts widen it. The router's rows and scores of the control and both forms at `218229de`, 128 tokens, with the scores as sums in f64:

- Before any expert differs the rows are 5e-7 apart in block 0 and 1.0e-3 in block 1 (medians, relative).
- The first swap is at row 54 of block 1: expert 237 at -4.5229 against 152 at -4.5233, where the scores of the row have a standard deviation of 0.51. The swaps of blocks 4 to 9 have gaps of 0.0003 to 0.003.
- By block 15, 47 of the 128 rows have swapped at least once, and the mixers carry that to later rows. The last row is 3.9e-2 apart when it first swaps, in block 16: -4.6257 against -4.6259.
- The control twice gives identical rows and experts. `first` against the control, neither with the shared product, runs the same course from a first swap in block 0.
- From block 36 to 37 the last row of the control parts from the two others, from about 0.1 to more than 0.4. The cause of that step is not known.

**Reading by routes from 512 tokens depends on the store.** With both forms it takes 280.5 ms at 513 tokens from the warm store, against 310.8 for the control that reads ahead, and 408.8 against 315.9 from the cold one. At 1,025 tokens it loses in both. So `ahead_from` stays at 512 until the pass can tell the two stores apart.

LWIE beside Splash through their servers, on the joined tree `3faf4c52`, which has neither form. Median time to the first text of 16 visits in ms, four texts at each length:

| Tokens | LWIE | Splash |
| ---: | ---: | ---: |
| 64 | 172.4 | 359.3 |
| 256 | 283.3 | 584.2 |
| 1,024 | 499.9 | 949.1 |

LWIE was faster on every text and in both pairs of processes. Its times at 64 and 256 tokens lie between those of the cold and the warm store above. The servers do not count the experts that a prompt reads, so how many were in the store is not known.

## History

- 2026-12-25 · First timing by size, by stage and by tile height. Opened with parts and small rooms written and tested in the emulator, before their first run on the Mac.
- 2026-12-25 · The forms timed at 17 to 513 tokens. `room-8` and `parts-2` win up to 257 tokens, and the pass takes both by the length of the prompt.
- 2026-12-25 · Both forms timed together from a cold and a warm store. They win up to 385 tokens, so the limit went from 256 to 384. The fidelity gate passes. Splash timed beside LWIE through the servers.
- 2026-12-25 · 449 tokens timed, and the limit went from 384 to 511, where the pass begins to read ahead.
- 2026-12-25 · 481 and 511 tokens timed: both gain, so the limit stays at 511. At 129 tokens the first token differs from the control's.
- 2026-12-25 · The gate passes with the attention of QWEN4-84 too. The changed token at 129 tokens comes from rounding that swaps near-equal experts.
