# QWEN4-81 · Which form of the routed experts suits a prompt chunk of 32 to 512 rows?

**Status.** Rejected · **Stage.** Device test · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 32 to 2,048 rows · **Opened.** 2026-12-25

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
| Decision | `eights` is rejected and its kernels left the code. The control stays on at every size |

## Forms

| Form | What it does | Result |
| --- | --- | --- |
| `pair-1` | Tiles of 16 rows | No size gains more than 0.012 ms, and 128 to 512 rows lose |
| `pair-4` | Tiles of 64 rows | As fast or slower at every size |
| `both` | One SIMD group multiplies gate and up | Slower from 32 to 512 rows |
| `pair-eights` | A tile of at most eight rows runs products of eight rows | Slower at every size |
| `pair-fill` | A threadgroup computes its table of code pairs | Level at every size, in prompts and in replies |
| Both products in one dispatch, as Splash does for small steps | | Not written here. [QWEN4-103](qwen4-103.md) wrote it later, and its stage takes 28% to 39% longer. Splash's own figure is a gain of 1% at 24 to 128 rows |
| The decode path's kernel for experts with one or two rows | | Not written. It takes about 7.3 µs for an expert at one row, and the tiles take 7.6 µs at 64 rows with 6.3 rows for an expert. *Quotients of measured times from two programs* |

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

Products of eight rows at `1d5dd9e4`. The first columns are the same sum, the last two are the matrix units alone over the same number of rows:

| Rows | Control | `eights`, steps of 32 | `eights`, steps of 16 | Units, 16 rows a product | Units, 8 rows a product |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.439 | 0.490 | 0.459 | 0.081 | 0.122 |
| 64 | 0.607 | 0.686 | 0.640 | 0.122 | 0.254 |
| 128 | 0.749 | 0.843 | 0.771 | 0.283 | 0.496 |
| 256 | 1.020 | 1.124 | 1.048 | 0.486 | 0.981 |
| 512 | 1.583 | 1.723 | 1.614 | 0.993 | 1.997 |
| 2,048 | 4.828 | 5.162 | 4.868 | 3.935 | 7.842 |

Variants of the control at the same commit, gate and up plus down:

| Rows | Control | Steps of 16 | Scales by each lane | Both | Weights not held | Splash's kernels |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.445 | 0.435 | 0.437 | 0.443 | 0.490 | 0.432 |
| 64 | 0.805 | 0.786 | 0.641 | 0.640 | 0.705 | 0.606 |
| 128 | 0.750 | 0.767 | 0.760 | 0.768 | 0.886 | 0.708 |
| 256 | 1.030 | 1.022 | 1.040 | 1.049 | 1.243 | 0.953 |
| 512 | 1.581 | 1.593 | 1.623 | 1.622 | 1.967 | 1.473 |
| 2,048 | 4.821 | 4.827 | 4.942 | 4.959 | 6.011 | 4.576 |

Whole prompts at the same commit, medians of eight visits in milliseconds. Both arms choose the same token at every length:

| Rows | Device time, control | `eights` | First token, control | `eights` |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 69.6 | 72.1 | 179.7 | 178.7 |
| 64 | 85.9 | 89.9 | 224.1 | 224.4 |
| 128 | 111.1 | 113.1 | 279.1 | 277.2 |
| 256 | 152.7 | 159.8 | 335.3 | 338.0 |
| 512 | 222.5 | 229.0 | 312.8 | 313.4 |
| 2,048 | 802.6 | 816.1 | 846.4 | 859.6 |

`fill` at `044d581a`. Kernels as above, 0.604 against 0.617 ms at 64 rows, 1.017 against 1.040 at 256, 1.579 against 1.579 at 512 and 4.828 against 4.815 at 2,048, the control first. Whole passes of a reply on two texts, 64 passes each, milliseconds of the device less than the control in the same pass:

| Rows | `fill` | The control again |
| ---: | ---: | ---: |
| 1 | 0.026 and 0.046 | 0.035 and 0.040 |
| 4 | 0.048 and 0.000 | 0.071 and 0.003 |
| 8 | 0.009 and 0.053 | 0.049 and 0.026 |

## Results

- **A product of eight rows takes as long as one of 16.** The same number of rows takes the matrix units twice as long in products of eight, from 64 rows on. So the empty rows of a tile cost no time that a shorter product could save, and the prediction was wrong.
- **`eights` then only adds work.** Apple's compiler refuses a product of eight rows whose operands both lie in registers, so the kernel copies the rows to threadgroup memory first.
- **Only fewer tiles or a cheaper decode can shorten a short chunk**, and the tiles are already one for each expert up to 32 rows.
- **The control stays the fastest of its variants at every size.** Steps of 16 inputs are level, scales decoded by each lane take up to 2.4% longer, and weights that are not held 12% to 19%. The table at 64 rows was disturbed: its control went from 0.878 to 0.666 ms between the first visits and the last.
- **Splash's first product is still faster**: 0.616 against 0.694 ms at 256 rows, 0.968 against 1.070 at 512 and 3.050 against 3.266 at 2,048. The second one is level.

## History

- 2026-12-25 · Counted and the present forms timed. Opened with the form `eights` written and tested in the emulator, before its first run on the Mac.
- 2026-12-25 · The first `eights` did not compile on the Mac: "M must be 16 or 32 if both inputs are cooperative tensors". The emulator had accepted it, and now refuses it too.
- 2026-12-25 · Written again with its rows in threadgroup memory. It keeps every bit with steps of 16, passes its test on the Mac and loses. The code is commit `1d5dd9e4`, in the history of the pull request.
- 2026-12-25 · Four variants of the control timed beside Splash's kernels. None wins.
- 2026-12-25 · `fill` written for the prompt and for the kernels of a reply: a threadgroup computes its table of code pairs, as Splash does, and does not copy it. Level everywhere, so it left the code. It is commit `044d581a`, in the history of the pull request.

## Next step

None for the forms of a tile. **Not explained:** Splash's first product takes about 0.45 µs of a core less for each threadgroup at 128 to 2,048 rows, whatever the rows of its tile (*arithmetic from the tables, over 20 cores*). Closing it would be worth about 3 ms of a prompt of 256 tokens and 17 ms at 4,000, 1% (*estimates*). The table of code pairs and the scales are ruled out. One difference is left that nobody timed: Splash keeps the codes of 64 outputs together for each 32 inputs, and our store keeps those of 32 outputs for each 64 inputs. The replies read the same order, so another one has to win there too, or at least not lose. [QWEN4-86](qwen4-86.md) timed it: it explains a third of the difference at 256 rows, and replies lose.
