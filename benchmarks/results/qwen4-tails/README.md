# What the waits between dispatches cost

Measured on 24 December 2026 for [issue #116](https://github.com/ddonofrio/lwie/issues/116), on the Mac mini with M5 Pro and 24 GiB, at commit `64cf5cd5`. [The note on tails](../../../modules/apple-m5-pro/qwen4/tails.md) explains each wait and each form. [QWEN4-50](../../../.agents/investigations/qwen4-50.md) holds the investigation. The whole run took 10 minutes, so the passes of 8 rows and the forms from 2 rows on need another one.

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

**No form wins at one row.** `early_route` is within the noise, and the others lose. What the polls and the counts cost is more than the tail they win back. The file `tails-1.tsv` has every column. The run was cut short in the second round, and no form has been timed at 4 rows.
