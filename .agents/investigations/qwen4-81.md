# QWEN4-81 · Which form of the routed experts suits a prompt chunk of 32 to 512 rows?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 32 to 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #183](https://github.com/ddonofrio/lwie/issues/183). [QWEN4-79](qwen4-79.md) chose the form of the routed experts at 2,048 rows. A follow-up turn of a chat adds 20 to 500 tokens, so most requests are short chunks, and an expert then gets few rows.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 64 to 256 rows, 65% to 40% of the rows that the products compute belong to no token. Products of eight rows would leave 44% to 22%. The count is below |
| Mechanism | A product takes 16 rows, and an expert of a short chunk often has eight or fewer. The matrix units accept products of eight rows. Competing explanation: decoding the weights and reading them sets the time of a tile, and then a shorter product saves little |
| Prediction | `eights` takes 0.05 ms or more off a block and chunk at 128 and 256 rows. *An estimate from a fit of the times at 256 to 2,048 rows, 2.5 µs for a tile's decode and 2.9 µs for a set of 16 rows* |
| Control | `pair-hold32-step32-once-bf16`, in the same command order |
| Order, measurement | Kernels alone over recorded routes, two blocks and four chunks, six rounds. Then whole prompts with `plain_step MODEL prompt`, in mirrored visits |
| Invariants | At 2,048 rows no time gets worse. The limits of the tests stay |
| Falsifier | No size from 32 to 512 rows gains in the whole prompt |
| Decision | Open. The form is on only at the sizes where the whole prompt gains |

## Forms

| Form | What it does | State |
| --- | --- | --- |
| `pair-1` | Tiles of 16 rows | Timed: no size gains more than 0.012 ms, and 128 to 512 rows lose |
| `pair-4` | Tiles of 64 rows | Timed: as fast or slower at every size |
| `both` | Both products in one dispatch, as Splash does for small steps | Timed: slower at every size |
| `pair-eights` | A tile of at most eight rows runs products of eight rows | Written. Equal bits with steps of 16 in the emulator. Not timed |
| The decode path's kernel for experts with one or two rows | | Not written: it takes about 7.3 µs for an expert at one row, and the tiles take 7.6 µs at 64 rows with 6.3 rows for an expert. *Quotients of measured times from two programs* |

## Evidence

Recorded routes of four texts, all 40 blocks (`chunk_tiles`), for a block and a chunk:

| Rows | Experts used | Rows for an expert | Tiles | MB of weights | Empty rows, sets of 16 | Empty rows, sets of 8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 60.4 | 4.2 | 60.4 | 103 | 75% | 55% |
| 64 | 81.2 | 6.3 | 83.6 | 138 | 65% | 44% |
| 128 | 104.4 | 9.8 | 114.2 | 178 | 53% | 32% |
| 256 | 129.1 | 15.9 | 159.2 | 220 | 40% | 22% |
| 512 | 154.3 | 26.6 | 234.9 | 263 | 27% | 14% |
| 1,024 | 178.6 | 45.9 | 372.5 | 304 | 17% | 8% |
| 2,048 | 199.7 | 82.1 | 634.7 | 340 | 10% | 5% |

Kernels alone on the Mac mini at `42195079`, milliseconds of the device for a block and a chunk, gate and up plus down:

| Rows | Control | `pair-1` | `pair-4` | `both` | Splash's kernels | Matrix units alone |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.432 | 0.431 | 0.454 | 0.479 | 0.430 | 0.081 |
| 64 | 0.615 | 0.616 | 0.695 | 0.702 | 0.596 | 0.122 |
| 128 | 0.756 | 0.782 | 0.886 | 0.864 | 0.718 | 0.283 |
| 256 | 1.018 | 1.133 | 1.236 | 1.208 | 0.948 | 0.486 |
| 512 | 1.583 | 1.881 | 1.941 | 1.921 | 1.473 | 0.972 |

In whole prompts at the same commit the routed experts take 35 of 103 ms of device time at 64 rows and 59 of 171 at 256. The prompt itself takes 226 and 336 ms, and much of the rest is waiting for the SSD.

## History

- 2026-12-25 · Counted and the present forms timed. Opened with the form `eights` written and tested in the emulator, before its first run on the Mac.

## Next step

Time `eights` at 32 to 2,048 rows, then in whole prompts.
