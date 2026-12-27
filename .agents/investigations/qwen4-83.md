# QWEN4-83 · Can a prompt tell by its first blocks how to read its experts?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts of 65 to 1,025 tokens · **Opened.** 2026-12-25

## Reason

[Issue #197](https://github.com/ddonofrio/lwie/issues/197). From 512 rows the pass reads every absent expert ahead, and below that it waits for the routes of each block. [QWEN4-82](qwen4-82.md) found that the faster way at 513 tokens depends on what the store holds.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 513 tokens waiting for the routes takes 280.5 and not 310.8 ms from a warm store, and 408.8 and not 315.9 from a cold one |
| Mechanism | A block that waits pays for the experts that it lacks, less what the device does meanwhile. Reading ahead pays for every absent expert, about 1,000 in any store, but beside the device. The first blocks show how many experts the others will lack |
| Prediction | At 513 tokens `probe-4` takes at most 10 ms more than the better way with either store. At 257 and 385 tokens from a cold store it takes 10 ms or more off, because reading ahead takes about 300 ms there. *Estimates* |
| Control | `best`, `few-all-routes` and `ahead`, in the same command order |
| Order, measurement | Whole prompts with `plain_step MODEL prompt`, in mirrored visits, from a cold and a warm store |
| Invariants | The bits do not change, and the limits of the tests stay |
| Falsifier | The first blocks lack another share of their experts than the later ones, and the pass chooses the slower way |
| Decision | On below 512 tokens, after two blocks (`Probe::BEST`). From 512 the pass reads ahead as before |

## Rule

After `Probe::blocks` blocks the pass compares two times for the rest: the work of the device plus what each block waits, and the larger of that work and the time to read every absent expert. The constants are a fit by hand of the medians in QWEN4-82 at 64 to 1,024 rows. The test `a_probe_reads_ahead_where_the_mac_mini_gained` holds the rule to seven of those cases. The runs below confirm its choice at 384 rows, which was a guess when the rule was written.

## Evidence

The device test takes both ways in one prompt and leaves the rows of plain steps, in the emulator.

Mac mini at `98d91eda` with this change, medians of six mirrored visits in ms until the first token. In this run the arms that read ahead leave the store another content, so the warm store of 257 to 449 tokens lacked 346 to 426 experts:

| Tokens, store | Waits for the routes | Reads ahead | `probe-2` | `probe-4` | `probe-8` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 257, cold | 318.8 | 308.4 | 311.6 | 312.1 | 309.7 |
| 385, cold | 361.7 | 310.9 | 316.2 | 319.1 | 321.0 |
| 449, cold | 423.4 | 315.7 | 324.1 | 330.8 | 341.9 |
| 513, cold | 415.9 | 313.8 | 323.1 | 329.4 | 342.0 |
| 769, cold | 520.8 | 386.3 | 393.6 | 401.2 | 415.5 |
| 257, warm | 249.5 | 307.3 | 243.6 | 248.0 | 248.3 |
| 385, warm | 268.1 | 307.4 | 266.6 | 267.6 | 267.5 |
| 449, warm | 286.9 | 309.7 | 286.8 | 286.0 | 288.6 |
| 513, warm | 284.1 | 318.1 | 319.9 | 319.4 | 312.9 |
| 769, warm | 392.1 | 376.6 | 382.9 | 387.5 | 389.7 |

- **Up to 449 tokens every probe chose the faster way in every visit**: ahead from the cold store and by routes from the warm one. All arms chose the same tokens.
- **Two blocks are enough**, and each further one costs time from a cold store.
- **At 513 tokens and above a probe does not pay.** It costs 7 to 29 ms from the cold store, and at 513 tokens it missed the 34 ms that waiting for the routes saves from the warm one.
- Up to 449 tokens the first column is `best` and the second `ahead`. From 513 they are `few-all-routes` and `best`. At 449 tokens neither it nor the probes had the sizes of few tokens, whose limit was 384 then.
- Not timed: `probe-1`.

A second run at `2e3734e5` has the sizes of few tokens (`Few::BEST`) up to 511 tokens, with the choice (`best`) and without it (`probe-0`). `few-0` is the choice without those sizes. Medians of six visits in ms until the first token:

| Tokens, store | `probe-0` | `best` | `few-0` | Blocks read ahead by `best` |
| --- | ---: | ---: | ---: | ---: |
| 65, cold | 215.5 | 209.8 | 230.2 | 0 |
| 129, cold | 254.8 | 252.8 | 275.8 | 0 |
| 449, cold | 400.9 | 328.8 | 323.1 | 37 |
| 481, cold | 402.9 | 326.8 | 323.4 | 37 |
| 511, cold | 415.2 | 328.0 | 324.0 | 37 |
| 65, warm | 91.5 | 91.5 | 105.1 | 0 |
| 129, warm | 112.6 | 112.9 | 126.0 | 0 |
| 449, warm | 244.0 | 243.1 | 262.2 | 0 |
| 481, warm | 243.3 | 244.0 | 262.3 | 0 |
| 511, warm | 254.3 | 253.7 | 269.7 | 0 |

- **From a cold store the choice takes 72 to 87 ms off at 449 to 511 tokens.** Up to 129 tokens it waits for the routes, as intended. Nothing is lost from a warm store: the medians differ by less than 1 ms.
- The choice changed no token: `best` and `probe-0` chose the same one at every length.
- **Open: once the pass reads ahead, the small rooms cost 3 to 6 ms**, at 449 to 511 tokens from a cold store. They are made before the choice, and from the warm store they gain 16 to 19. A pass that reads ahead with larger rooms than it began with is not written.
- **A group, not a prompt, is probed.** A group has up to 8,192 rows and the chunks of a prompt are about equal, so the last group of a longer one is nearly always large too. The first prompt that ends in a group of fewer than 512 rows has 49,601 of them, and 3.6% of the lengths up to 131,072 do. That case is not timed.

The three cases that the review asked for, at `b933f9e5` on the [steady testbed](../../benchmarks/steady.md), with the fan at its maximum and High Power. Every run was accepted. The testbed cannot show the GPU clock of prompts under a second. Medians of six visits in ms until the first token. Another text means 1,024 tokens of one before each prompt, whose last 256 left their experts in the store (`--after 1024`):

| Tokens, store | Waits (`probe-0`) | Default | `ahead` | Blocks read ahead by the default |
| --- | ---: | ---: | ---: | ---: |
| 257, another text | 281.7 | 284.1 | 333.3 | 0 |
| 449, another text | 362.8 | 344.3 | 340.0 | 37 |
| 511, another text | 387.1 | 352.8 | 349.4 | 37 |
| 257, cold | 311.3 | 297.2 | 293.7 | 37 |
| 257, warm | 241.8 | 243.8 | 293.7 | 0 |

- **After another text the default chooses the faster way in every visit**: the medians are 19 and 34 ms sooner at 449 and 511 tokens. Its probe costs 3 to 4 ms against reading ahead from the start.
- At 257 tokens it gains 14 ms from a cold store. The 2 ms that it loses elsewhere are inside the range of its visits, 11 to 31 ms.
- **The default is not equal to the better fixed way.** By the medians it is 2 to 4 ms behind it in every row of this table, 0.8% to 1.2%. That is what the choice costs.
- At 2,498 and 8,642 tokens nothing changes: 948.6 and 943.0 ms, 3,295 and 3,297 ms (three visits), with the same blocks read ahead.
- No arm changed a token, and all 14 device tests of `prompt` and `prompt_product` pass. The largest footprint is 18.83 GB.

## History

- 2026-12-25 · Opened with the choice written and tested in the emulator, before its first run on the Mac.
- 2026-12-25 · Timed from 257 to 1,025 tokens. On below 512 tokens with two blocks.
- 2026-12-25 · Timed at 65 to 511 tokens together with the sizes of few tokens. The gain holds.
- 2026-12-26 · Timed after another text, at 257 tokens and in long prompts. The default holds in each.
