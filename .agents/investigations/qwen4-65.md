# QWEN4-65 · What does a pass pay for changing from one kernel to the next?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Whole passes of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, 1, 4 and 8 rows · **Opened.** 2026-12-25

## Reason

[Issue #160](https://github.com/ddonofrio/lwie/issues/160). In [QWEN4-51](qwen4-51.md) eight copies of one dense kernel that take turns cost up to 6 µs a dispatch, and the order of a pass costs the projections 0.58 ms at four rows. A pass of one row has 522 dispatches of many kernels, and most kernels return only in the next block.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The expert products take 2.75 to 2.80 ms in the step and 2.33 alone at one row, with 0.4 unexplained ([QWEN4-36](qwen4-36.md)). The mixes and the recurrent step also take longer in the pass than alone |
| Mechanism | The code of a kernel leaves a cache of limited size, likely that of the instructions, before the kernel runs again. Loading it takes time at each change |
| Competing explanation | The weights or the rows that a dispatch reads are farther away in a pass than in a chain of one kernel. Or a kernel takes longer beside its neighbours in the same group of dispatches |
| Prediction | An estimate, no finding: the pass by kernel takes 1 to 2 ms less at four rows, and 0.5 to 1.5 less at one |
| Control | The replay of the finished pass in its own order, twice |
| Inputs | Trees after 800 tokens of a code text, 64 passes for each size, every expert in the store |
| Invariants | The same dispatches and barriers in every order, and the same dispatches side by side. The variants of the kernels give the bits of the usual ones |
| Falsifier | Under 0.3 ms between the two orders at one row and at four. Then the work ends here |
| Measurement | `verify_pass kernels`: device time of each replay less that of `as run` in the same pass, the arms in rotated and mirrored order, mean with its standard error |
| Decision | A kernel changes only where the whole pass gains |

## Arms

| Arm | What it tells |
| --- | --- |
| `as run`, `again` | The control and the noise |
| `by kernel` | All groups with the same kernels one after another. The difference is the pool |
| `in blocks` | The blocks in their order, and `by kernel` inside each. It tells whether the number of changes counts or how far apart the uses of a kernel are |
| `apart`, `apart, by kernel` | A barrier after every dispatch, so that nothing runs side by side. The same comparison without the effect of the neighbours |
| `no empty` | The pass without its dispatches of no threadgroup, two in each block when no expert is missing. Only a replay knows them before, so this is a ceiling |
| `warm 1`, `warm 20`, `warm 40` | That many threadgroups of the next kernel already run beside the dispatch before it. It tells whether its code can come early. The expert step takes no part, because its kernels count their threadgroups |
| `small`, `small, by kernel` | Every library compiled with `MTLLibraryOptimizationLevelSize`. By kernel, the cost of slower code shows without the changes |
| `lean` | The expert passes without the forms in registers that no tile takes, because the matrix units have those tiles |
| `lean, one down` | Also with one copy of the product of down in a chained kernel, where the usual one has two |
| `lean, one row` | Also without the forms for more than one row, so for passes of one row only |

The expert step was the only place with code of forms that are off. The mixes and the dense products leave theirs out when they compile.

## Results

On 2026-12-25 on the Mac mini, twice: commits `11dffa66` and `0a204833`, 9,348 experts, 64 passes for each size, none with a missing expert. Splash and `lwied` were stopped. Milliseconds of the device that an arm saves against `as run` in the same pass: the mean of the first run, then of the second. The standard error is 0.02 to 0.03. A minus is a loss.

| Arm | 1 row | 4 rows | 8 rows |
| --- | ---: | ---: | ---: |
| Median of `as run`, ms | 11.92 · 11.94 | 16.26 · 16.32 | 19.36 · 19.31 |
| `again` | 0.02 · -0.01 | -0.02 · 0.00 | 0.01 · 0.02 |
| **`by kernel`** | **0.93 · 0.92** | **1.12 · 1.06** | **1.12 · 1.10** |
| `in blocks` | 0.14 · 0.12 | 0.01 · 0.01 | 0.05 · 0.04 |
| `apart` | -0.18 · -0.21 | -0.24 · -0.26 | -0.20 · -0.24 |
| `apart, by kernel` | 0.77 · 0.75 | 0.95 · 0.93 | 0.92 · 0.91 |
| `no empty` | 0.02 · 0.04 | -0.01 · -0.03 | 0.08 · 0.01 |
| `small` | 0.01 · 0.00 | 0.01 · -0.06 | -0.02 · -0.02 |
| `small, by kernel` | 0.90 · 0.93 | 1.12 · 1.15 | 1.12 · 1.13 |
| `lean` | 0.05 · 0.03 | -0.05 · -0.08 | -0.12 · -0.08 |
| `lean, one down` | -0.01 · 0.01 | -0.12 · -0.12 | -0.14 · -0.15 |
| `lean, one row` | 0.07 · 0.05 | | |
| `lean, one row, one down` | 0.03 · 0.04 | | |
| `warm 1` | -0.63 | -1.04 | -0.94 |
| `warm 20` | -0.34 | -1.12 | -0.73 |
| `warm 40` | -0.53 | -1.74 | -1.43 |

| Dispatches of a pass | 1 row | 4 rows | 8 rows |
| --- | ---: | ---: | ---: |
| All, and those with no threadgroup | 521, 80 | 531, 80 | 531, 80 |
| Changes of kernel `as run` | 509 | 519 | 519 |
| Changes `in blocks` | 429 | 508 | 508 |
| Changes `by kernel` | 187 | 190 | 190 |

- **A pass pays 0.9 ms at one row and 1.1 ms at 4 and 8 for its order**, 6% to 8% of its time. The falsifier is not met. The prediction was right at one row, and at the low end at four.
- **That is about 3 µs for each change that the sorted order avoids.** It fits [the law](qwen4-51.md), 1.5 to 2.2 µs a dispatch for kernels of 256 statements. The neighbours are not the cause: with a barrier after every dispatch the sorted order gains as much, 0.95 to 1.19 ms over `apart`.
- **No order that a real pass could take gets it back.** Inside a block hardly any dispatches can stand together.
- **An empty dispatch costs nothing that shows.**
- **The compiler option does not make these kernels smaller.** Their files are equal or larger with it, so `small` tests nothing about size.
- **Code that never runs seems to cost nothing.** `lean, one row` cuts the file of the chained expert kernel from 336 to 107 KB and gains 0.05 to 0.07 ms at one row. `lean` loses at 4 and 8 rows, for no known cause.
- **A kernel that starts early makes the pass slower.** Its threadgroups also do work of their own, so the arm does not separate that work from the load of the code.

The bits of `small` and of every `lean` form are the usual ones, in 16 of 16 passes at each size.

### Shorter code for the experts

The branches of the usual kernels unroll their loops and hold both halves of a turn. Three forms run less code for the same work. The third is on for passes of 1 to 4 rows.

| Form | What it changes |
| --- | --- |
| `short units` | A turn of the loops around the matrix units takes 32 inputs and not 64 |
| `short lanes` | The same for the products in registers |
| `short route` | The choice of the experts and the lists after it: loops that are not unrolled, and one exponential for each lane |

On 2026-12-25 at 19:09 UTC on the Mac mini, commit `c0aae0f9`, trees of three texts, peak 18.80 GB. Milliseconds of the device that a form saves against the usual one in the same pass, one value for each text.

| Form | 1 row | 2 rows | 4 rows | 8 rows | 16 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Median of the usual pass, ms | 11.86 · 11.86 · 11.85 | 13.43 · 13.44 · 13.27 | 15.52 · 15.71 · 15.00 | 18.12 · 18.77 · 17.47 | 22.85 · 23.63 · 21.76 |
| Usual again | 0.02 · 0.02 · 0.00 | 0.02 · 0.02 · 0.01 | -0.06 · 0.07 · -0.06 | -0.03 · 0.07 · -0.02 | -0.01 · -0.07 · 0.05 |
| `short route` | 0.09 · 0.05 · 0.10 | 0.03 · 0.06 · 0.06 | 0.05 · 0.04 · 0.06 | 0.00 · 0.06 · -0.03 | 0.00 · 0.01 · 0.04 |
| All three | | | | -0.20 · -0.13 · -0.18 | -0.31 · -0.26 · -0.28 |

- **The shorter products bring nothing.** `short units` loses 0.03 to 0.18 ms at 8 rows and 0.24 to 0.29 at 16, and is level below. `short lanes` is slower in most places, by 0.02 to 0.11. Both are out of the code. Commit `c0aae0f9` has them.
- **`short route` may gain about 0.06 ms at 1, 2 and 4 rows.** All nine values are positive, against a mean of 0.01 for the usual form again. One run does not prove a difference of this size, so a longer one repeated it.

**The longer run repeats the gain**, at 23:05 UTC and commit `3d7f3ecb`, with [the fan at its maximum](https://github.com/ddonofrio/lwie/pull/212) and High Power. The rule for steady runs accepted all three. 290 passes a cell, milliseconds saved, one value for each text, peak 18.73 GB:

| Form | 1 row | 2 rows | 4 rows |
| --- | ---: | ---: | ---: |
| Usual again | 0.016 · -0.006 · 0.004 | 0.033 · 0.009 · 0.017 | -0.004 · -0.004 · 0.009 |
| `short route` | 0.042 · 0.030 · 0.036 | 0.076 · 0.083 · 0.077 | 0.065 · 0.057 · 0.062 |

So it is the usual form up to 4 rows (`Form::short_route`). A pass takes 11.6, 13.0 and 14.7 to 15.2 ms, and the gain is 0.3% to 0.6% of it.

**Decision.** `short route` goes in for 1 to 4 rows. The cost is real, and no other arm gets it back. What is left is less code on the path that runs, as in the short dense kernels of [QWEN4-51](qwen4-51.md). The mixes with 162 dispatches a pass and the recurrent step with 30 are the next candidates, and that work belongs to their own entries.

## Evidence

- Code: [the orders](../../modules/apple-m5-pro/qwen4/compute/src/order.rs), `Engine::replay` and `Command::hold` of [the device layer](../../modules/apple-m5-pro/qwen4/compute/src/metal/mod.rs), and [the program](../../modules/apple-m5-pro/qwen4/compute/examples/verify_pass/kernels.rs)
- The arms that lost are out of the code: `no empty`, `small`, `lean` and `warm`. Commit `0a204833` has them.
- [How to run it](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#time-the-verify-pass)
- Raw output on the Mac mini: `~/lwie-handoffs-results/turn-2/kernels.tsv` and `kernels-warm.tsv`
- The law of the cost: `kernel_change` in [QWEN4-51](qwen4-51.md). A dispatch of 16 threadgroups gains 0.11 µs with four kernels of 64 statements in turn, and 1.61 with four of 256.
- Raw output of the shorter forms on the Mac mini: `~/lwie-expert-step-results/short`, and of the second run `~/lwie-dense-products-results/fan-turn`
- **Missing.** How many instructions of each kernel run, and why `lean` loses at 4 and 8 rows.

## History

- 2026-12-25 · Opened, with the replays and the first variants written.
- 2026-12-25 · Measured twice. The cost is confirmed, and no arm gets it back. The arms that lost leave the code.
- 2026-12-25 · Shorter code for the experts timed. The products lose and are out, and the route needs a second run.
- 2026-12-25 · The second run repeats the gain of the route, and it goes in up to 4 rows.

## Next step

The cost of each kernel by itself: `verify_pass kernels` now also moves all dispatches of one kernel to the front and leaves the rest in order. That run takes a few minutes on the Mac mini. Shorter code for the mixes and the recurrent step is open.
