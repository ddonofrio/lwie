# What the waits between dispatches cost

> **Speeds on this page are provisional.** [Why](../README.md#speed-is-being-measured-again)

Measured on 24 and 25 December 2026 for [issue #116](https://github.com/ddonofrio/lwie/issues/116), on the Mac mini with M5 Pro and 24 GiB, at the commits `64cf5cd5` and `010bfbe8`. [The note on tails](../../../modules/apple-m5-pro/qwen4/tails.md) explains each wait and each form. [QWEN4-50](../../../.agents/investigations/qwen4-50.md) holds the investigation. None of these forms is in the code. The commits are in the history of the branch of the issue.

## The waits

`plain_step waits` replays finished passes with every expert in memory, after 850 to 1,250 tokens of code. Each arm leaves out one kind of barrier, and the cost of a wait is the time that this saves. Those replays read unfinished values, so only their times count. Milliseconds on the device, two runs:

| Wait | Waits a pass | 1 row | 4 rows | 8 rows, one run of 3 passes |
| --- | ---: | ---: | ---: | ---: |
| **All** | 427 | **2.70, 2.75** | **3.96, 3.91** | **3.29** |
| Route → expert products | 40 | 0.59, 0.63 | 1.11, 1.01 | 1.01 |
| Mix → route | 40 | 0.21, 0.24 | 0.57, 0.61 | 0.24 |
| Recurrent step → output product | 30 | 0.14, 0.17 | 0.54, 0.56 | 0.27 |
| Attention → output product | 10 | 0.10, 0.11 | 0.45, 0.35 | -0.04 |
| Mix → input products and head | 41 | 0.20, 0.24 | 0.38, 0.39 | 0.38 |
| Input products → recurrent step or store | 40 | 0.17, 0.20 | 0.44, 0.26 | 0.04 |
| First half of a mix → second half | 81 | 0.31, 0.34 | 0.42, 0.19 | 0.20 |
| *The same pass again* | | *up to 0.05* | *0.17, 0.12* | |

The whole pass takes 12.51 ms at one row and 19.67 ms at four. The other kinds cost 0.1 ms or less at one row. Barriers for listed buffers save nothing at one row, and 0.32 and 0.41 ms at four, which is only two to three times the noise. Files: `waits-1.tsv`, `waits-1b.tsv`, `waits-4.tsv`, `waits-4b.tsv` and `waits-8.tsv`.

## The forms in passes of several rows

`verify_pass tails` at `010bfbe8`. Every form ran the same pass, one after another in a rotating order, with every expert in memory. The table has the median device time that a form saves, in milliseconds. No pass ran again.

| Form | 1 row, 63 passes | 2 rows | 4 rows, 52 passes | 8 rows | 4 rows, barriers kept | 4 rows, counts only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Whole pass* | *12.38* | *14.66* | *18.37* | *22.47* | | |
| *The same again* | *-0.01* | *0.07* | *-0.01* | *0.00* | | |
| **Router beside the mix** | 0.03 | 0.06 | **0.10** | 0.05 | -0.04 | -0.05 |
| Output product beside the mixer | -0.53 | 0.06 | 0.07 | 0.02 | -0.02 | 0.03 |
| Recurrent step beside its products | | | -0.38 | | -0.62 | -0.52 |
| Input products beside the mix | -0.53 | | -2.05 | | -2.52 | -0.05 |
| Mix beside the product before it | | | -0.45 | | | |
| Shared expert beside the router | -0.30 | -0.77 | -1.09 | -0.72 | | |
| Gates and sum of the n-grams in one dispatch | -0.03 | 0.01 | -0.01 | 0.01 | | |
| Write of the recurrent state beside the mix | | | 0.01 | | | |

*Barriers kept* runs the kernels of the form behind a barrier. *Counts only* has the first dispatch count, and the usual kernel after a barrier. An empty cell was not timed.

The two forms that did not lose at 4 rows ran again at `028eb0d2`, 160 passes of each of four texts. Saved milliseconds, one figure for each text:

| Form | 1 row | 2 rows | 4 rows | 8 rows |
| --- | ---: | ---: | ---: | ---: |
| *The same again* | *0.01, 0.00, 0.01, 0.02* | *-0.01, 0.05, 0.02, 0.01* | *0.02, -0.01, -0.01, 0.00* | *0.00, 0.00, 0.01, 0.00* |
| **Router beside the mix** | -0.03, -0.02, 0.01, 0.03 | 0.02, 0.03, 0.03, 0.02 | **0.10, 0.08, 0.05, 0.07** | 0.02, 0.00, 0.02, 0.06 |
| Output product beside the mixer | -0.49, -0.49, -0.50, -0.46 | 0.00, 0.03, 0.03, 0.03 | -0.01, 0.04, 0.01, -0.01 | 0.01, 0.02, -0.02, 0.06 |

**The router wins at 4 rows on every text, by 0.3% to 0.5% of the pass.** Elsewhere it does not leave the noise. The input products beside the mix also changed bits on the device, which the emulation had not shown.

## The router on the later engine

The form that stays, for 3 and 4 rows only, on a tree with the router of 64 threadgroups, the later mixes, the dense products over BF16 and the faster expert products (`2480f4b1`). `verify_pass experts` with three texts, 150 to 159 passes for each figure, each form with and without the early router. A pass takes 15.0 ms at 3 rows and 15.9 at 4. Milliseconds saved against the default of the expert products:

| Form | 3 rows | 4 rows |
| --- | ---: | ---: |
| *The same again* | *-0.03, -0.06, -0.03* | *0.00, -0.01, -0.03* |
| **With the early router** | **0.02, 0.04, 0.00** | **0.02, 0.01, 0.00** |
| Expert outputs in f32 | -0.09, -0.07, -0.07 | -0.07, -0.11, -0.12 |
| The same with the early router | -0.04, 0.01, -0.04 | -0.04, -0.05, -0.04 |

The gain is 0.00 to 0.04 ms beside the default and 0.03 to 0.09 beside the form in f32. That is less than on the older engine and close to the noise. But all twelve signs agree, and no pass ran again. So it ran once more on the engine that followed.

## The router on the engine of 25 December

The same command at `254ee0f4`, which has the short code of the mixes and the faster prompts. Three texts, 155 to 158 passes for each figure. Milliseconds that the early router saves against the default, as the difference of what each saves against the plain form:

| | 3 rows | 4 rows |
| --- | ---: | ---: |
| Device time | 0.06, 0.05, 0.03 | 0.07, 0.04, 0.02 |
| **From the call to the result** | **-0.02, -0.02, -0.07** | **-0.01, -0.03, -0.08** |
| *Device time of the plain form again* | *0.01, 0.04, 0.01* | *0.08, 0.06, 0.00* |

**The pass gets longer on every text, so the router left the code.** No pass ran again. Swap rose by 81 MB during the runs, without a thermal warning.

## The forms at one row

`plain_step tails`, on a text that repeats its last tokens. The table has the device time that each form saves in a step of 12.6 ms, in two rounds. The repeated arm moves by 0.006 ms at most.

| Form | Saves |
| --- | ---: |
| `early_route` | 0.02, 0.00 |
| `settle_beside` | -0.04, -0.02 |
| `early_state` | -0.15, -0.15 |
| `early_mix` | -0.17, -0.19 |
| `early_output` | -0.47, -0.46 |
| `early_inputs` | -0.51, -0.50 |
| All that keep the bits | -0.63, -0.63 |
| All | -0.68, -0.68 |

**No form wins at one row.** `early_route` is within the noise, and the others lose. What the polls and the counts cost is more than the tail they win back. The file `tails-1.tsv` has every column. The run was cut short in the second round.
