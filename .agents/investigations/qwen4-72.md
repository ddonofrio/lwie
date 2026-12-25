# QWEN4-72 · Can the draft's run lose the time that it spends beyond its reads, outside the head?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** DFlash2 for Qwen4-35B-A3B on Apple M5 Pro, eight rows, one sequence · **Opened.** 2026-12-25

## Reason

[Issue #149](https://github.com/ddonofrio/lwie/issues/149). A run takes 1.975 ms in every cycle ([QWEN4-41](qwen4-41.md)), of which the head takes about 0.70. Prose keeps few tokens a cycle, so it pays most for a fixed cost.

## Explanation

| Field | Record |
| --- | --- |
| Observation | In the first form of the kernels, the parts outside the head took 1.48 to 1.57 ms alone. Their 175 MB need 0.57 ms at 307 GB/s. The attention took 0.36 to 0.46 for 0.07 of reads, the convolution weights 0.17 for 0.02, and down 0.23 for 0.12 |
| Mechanism | The attention multiplies in the general registers and reads FP32. The small products divide their reads among few SIMD groups, and each group waits for one read after the other. The products multiply 16 rows for 8. Competing explanation: a short dispatch costs a fixed time that no form of its kernel changes |
| Prediction | The attention with its join takes less than 0.20 ms. Eight SIMD groups save 0.05 ms or more over the products, and so does one number for each value |
| Limit of the gain | About 0.7 ms a run, if every part reached the stated bandwidth |
| Control | The default of QWEN4-41, twice in the same program, and that entry's program at `e9f51be2`, because the sums of every form now lie closer together |
| Inputs | The texts, captures and draft of QWEN4-41 |
| Invariants | Eight SIMD groups give the guesses of the default. Every form gives the same bits twice, however the rows of the window arrive |
| Falsifier | No form shortens its own dispatches by 0.03 ms, or all together shorten the run by less than 0.15 |
| Measurement | `examples/draft time`: the median of 101 runs of each arm in turns, and each dispatch alone for each arm. `record` for each form that wins time, then `drafts.py score` for the tokens a pass |
| Arms | The window in int8 with 2, 4 and 8 parts, and in BF16 with 4. Eight SIMD groups. One tile for each threadgroup, with four and eight SIMD groups. Two SIMD groups for gate and up. One number for each value. Int8 with eight groups and one tile, with and without the second numbers |
| Decision | A form becomes the default if the time a token is lower, from the run's time and the tokens a pass |

## Evidence

- [The forms](../../modules/apple-m5-pro/qwen4/draft.md#how-the-kernels-save-time), [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/draft/kernels.metal) and [the program](../../modules/apple-m5-pro/qwen4/compute/examples/draft/run.rs)
- [The device tests](../../modules/apple-m5-pro/qwen4/compute/tests/draft_run.rs), which pass in the emulation of the GPU on Linux
- Raw logs and records: `~/lwie-draft-results/149` on the Mac mini.
- **Missing.** The run inside a cycle of the engine.

## Results

On the Mac mini (M5 Pro, 24 GB) on 2026-12-25, alone on the machine, with swap at 1,214 to 1,230 MB throughout. Medians of 101 runs in turns, four joined rows and the reduced head. Each program ran twice.

| Form | GPU ms | Rows with the candidates of the first line, of 1,407 |
| --- | ---: | ---: |
| The default of QWEN4-41 | 1.969, 1.977 | |
| The program of QWEN4-41 itself (`70744d2f`) | 1.981 | |
| Window in int8, 2 parts | 1.615, 1.627 | 1,276 |
| Window in int8, 4 parts | 1.574, 1.584 | 1,278 |
| Window in int8, 8 parts | 1.570, 1.575 | 1,271 |
| **Window in BF16, 4 parts** | 1.575, 1.584 | 1,379 |
| Eight SIMD groups | 1.941, 1.951 | 1,407 |
| One tile for each threadgroup | 1.964, 1.972 | 1,407 |
| Both | 1.933, 1.940 | 1,407 |
| One number for each value | 1.930, 1.937 | 1,263 |
| Two SIMD groups for gate and up | 1.971, 1.983 | 1,407 |

The winners together, at `0951a54e`:

| Form | GPU ms |
| --- | ---: |
| **BF16 in 4 parts, eight SIMD groups, one tile** | **1.528, 1.531** |
| The same again | 1.534, 1.527 |
| With 8 parts: the default now | 1.521, 1.525 |
| With 2 parts | 1.567, 1.572 |
| With int8 | 1.538, 1.537 |
| With one number for each value | 1.490, 1.489 |
| With the exact window in FP32 | 1.929, 1.933 |
| With four SIMD groups | 1.564, 1.562 |
| With two tiles | 1.545, 1.543 |
| With eight SIMD groups for the head | 1.583, 1.582 |
| With steps of 64 inputs | 1.632, 1.625 |

Each dispatch alone, ms, before and after:

| Part | Before | After |
| --- | ---: | ---: |
| Attention, with its join and the turn of the queries | 0.398 | 0.087 |
| Convolution weights | 0.085 | 0.062 |
| Queries, keys, values | 0.071 | 0.059 |
| Context keys and values | 0.044 | 0.032 |
| Gate and up | 0.191 | 0.193 |
| Down | 0.111 | 0.110 |
| Attention output | 0.051 | 0.052 |
| Head | 0.698 | 0.698 |
| All | 1.766 | 1.413 |

**The prediction held for the attention, and not for the rest.** The attention asked for less than 0.20 ms and takes 0.087. More SIMD groups with one tile save 0.035 ms and not 0.05, and one number for each value 0.04. All together shorten the run by 0.45 ms, 23%.

**The tokens a pass do not change beyond the noise.** `drafts.py` on 4,060 starts of four texts, with the draft's odds cut at 0.9:

| Record | Rows with the candidates of `dflash.py` | Odds shared, mean | Sampled: chain, 16-row tree | Temperature 0: chain, 8-row tree |
| --- | ---: | ---: | ---: | ---: |
| `dflash.py` | | | 2.6273, 2.9242 | 2.3548, 2.5612 |
| The default of QWEN4-41 | 99.51% | 99.97% | 2.6274, 2.9244 | 2.3548, 2.5612 |
| Window in BF16 | 97.44% | 99.84% | 2.6297, 2.9248 | 2.3561, 2.5631 |
| Window in int8 | 91.06% | 99.48% | 2.6292, 2.9276 | 2.3561, 2.5595 |
| One number for each value | 90.47% | 99.43% | 2.6302, 2.9256 | 2.3534, 2.5663 |
| The winners together | | | 2.6298, 2.9248 | 2.3561, 2.5631 |
| The winners and one number | | | 2.6267, 2.9246 | 2.3534, 2.5660 |

- BF16 and int8 take the same time, and BF16 stays closer to the scalar form. So BF16 is the default.
- One number for each value takes 0.04 ms off, about 0.2% of a cycle. Its paired change in tokens a pass is −0.12% for the chain (95%: −0.32% to +0.02% sampled, −0.29% to 0 at temperature 0). A gain is not shown, so it stays off.
- Eight SIMD groups add the parts of a sum in another order. All 1,407 rows kept their candidates with the exact window, and 13 changed one with the window in BF16.
- Eight parts won against four in both runs of each window, by 0.004 to 0.009 ms.
- The run is still 0.11 ms longer than its dispatches alone, which is what 58 steps wait.
- One device test first failed: after other drafts in the same process, the device counted 5.3 MB more for a load than its buffers take. Alone it passed. With a load before the count it passes in every order. What the device keeps is not known.

**The final form keeps every token, with both drafts.** Recorded at `e93447ff` with eight parts, on 4,060 starts of each draft, cut at 0.9. The figures are the tokens a pass of the chain:

| Draft and rule | `dflash.py` | The default | Change, with the paired 95% interval |
| --- | ---: | ---: | ---: |
| incoai, sampled | 2.6273 | 2.6297 | +0.091% (−0.003% to +0.272%) |
| incoai, temperature 0 | 2.3548 | 2.3561 | +0.058% (0 to +0.176%) |
| RadixArk, sampled | 2.5753 | 2.5753 | +0.002% (−0.008% to +0.011%) |
| RadixArk, temperature 0 | 2.3470 | 2.3497 | +0.116% (0 to +0.293%) |

- No chain is below the scalar form's. RadixArk's at temperature 0 is 0.016 points past the 0.1% of [the check](qwen4-41.md#results), on the side of more tokens, and its interval reaches zero. The engine's draft is incoai's, which is inside on both rules.
- Without the cut the changes are +0.001% for incoai's draft and +0.004% for RadixArk's.
- Rows with the candidates of `dflash.py`: 97.37% and 97.22%. Odds shared, mean: 99.83% and 99.84%.
- A change in either direction means that the default is not the scalar form bit for bit. The design asks for that closeness only of the exact window.
- Eight parts against four, with incoai's draft: 99.49% of the rows have the same candidates, and the chains are 2.6297 against 2.6298 sampled, and 2.3561 for both at temperature 0.

## Before the device

In the emulation, on a random draft of one layer, against the default: 112 candidates over seven rows, and the largest difference of a common candidate's score. Random weights make the attention flat, so they say little about the real draft.

| Form | 150 rows in the window | 2,090 rows |
| --- | ---: | ---: |
| BF16 in the matrix units | 112, 0.05 | 108, 0.25 |
| Int8 in the matrix units | 108, 0.22 | 110, 0.27 |
| One number for each value | 109, 0.18 | |

The difference of BF16 at 2,090 rows comes with the seven oldest tokens that the form leaves out.

## History

- 2026-12-25 · Opened before any run on a device.
- 2026-12-25 · Added one tile for each threadgroup, still before any run. The convolution weights have 8 groups for 16 cores, and the target's stream mixes had gained from more and smaller groups.
- 2026-12-25 · Confirmed on the Mac mini. BF16 in the matrix units, eight SIMD groups, one tile and eight parts are the default.
- 2026-12-25 · Added the record of the final form with both drafts.

## Next step

Measure the draft inside a cycle of the joined engine. Of the 1.53 ms, the head takes 0.70, which the list of [issue #141](https://github.com/ddonofrio/lwie/issues/141) shortens. Gate and up with down take 0.30, close to the 0.35 of their bytes at 307 GB/s, so nothing large is left outside the head.
