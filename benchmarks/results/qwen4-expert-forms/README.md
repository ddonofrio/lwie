# Forms of the expert products

Measured on 25 December 2026 for [issue #130](https://github.com/ddonofrio/lwie/issues/130), on the Mac mini with M5 Pro and 24 GiB. [The note on the expert pass](../../../modules/apple-m5-pro/qwen4/expert-pass.md#what-may-close-the-gap) explains each form, and [QWEN4-58](../../../.agents/investigations/qwen4-58.md) holds the investigation.

## In whole passes

`verify_pass experts` at commit `ee56be9e`, 8,866 expert slots, three texts of `sequences.txt` from token 500 on. Every form runs the same pass, one after another in a rotating order, and only passes with every expert in memory count: 123 to 160 for each cell. The table has the median device time that a form saves, in milliseconds, one figure for each text.

| Form | 1 row | 2 rows | 4 rows | 8 rows |
| --- | ---: | ---: | ---: | ---: |
| *Whole pass before* | *12.36, 12.40, 12.36* | *14.46, 14.48, 14.40* | *18.28, 18.39, 17.98* | *21.80, 22.09, 21.05* |
| *The same again* | *0.00, 0.01, 0.00* | *-0.03, -0.03, 0.01* | *-0.01, -0.03, 0.01* | *0.01, -0.01, -0.02* |
| `narrow` | 0.07, 0.07, 0.08 | 0.16, 0.12, 0.14 | 0.12, 0.09, 0.10 | 0.19, 0.10, 0.12 |
| `wide` | 0.02, 0.01, 0.01 | 0.00, -0.01, 0.01 | 0.21, 0.15, 0.25 | 0.23, 0.17, 0.20 |
| `narrow`, `wide` | 0.06, 0.05, 0.06 | 0.15, 0.12, 0.15 | 0.29, 0.27, 0.33 | 0.42, 0.40, 0.38 |
| `narrow`, `wide`, `rounded` | 0.08, 0.10, 0.08 | 0.16, 0.15, 0.15 | 0.41, 0.40, 0.45 | 0.65, 0.59, 0.66 |
| The same and `lean` | 0.08, 0.09, 0.08 | 0.18, 0.15, 0.19 | 0.31, 0.29, 0.38 | 0.46, 0.41, 0.44 |
| **`narrow`, `wide`, `rounded`, `ahead`** | **0.20, 0.20, 0.19** | **0.27, 0.22, 0.26** | **0.53, 0.53, 0.56** | **0.74, 0.71, 0.69** |
| The same and `lean` | 0.17, 0.21, 0.21 | 0.23, 0.23, 0.25 | 0.42, 0.39, 0.45 | 0.62, 0.55, 0.54 |

- **Four forms together win at every size on every text.** `lean` takes some of it back from 4 rows on, so it is out of the kernel.
- `rounded` gives 0.12 of the 0.54 ms at 4 rows and 0.2 to 0.3 of the 0.71 at 8. It rounds the outputs once more, so it waits for the fidelity gate.
- **Not timed:** the three forms without `rounded`, which are the default now, and any form on the later router and mixes of the engine.

## Alone

The timing program at the same commit, 40 blocks in a command, every expert in memory, one run of 12 rounds. Milliseconds on the device:

| Rows | Before | Splash's chained kernel | `narrow`, `wide`, `rounded`, `ahead`, `shared-tiles` | All six, with `lean` | Only reading the routed experts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.31 | 2.43 | 2.22 | 2.23 | 2.01 |
| 2 | 3.82 | 3.81 | 3.54 | 3.64 | 3.24 |
| 3 | 4.83 | 4.64 | 4.35 | 4.48 | 4.09 |
| 4 | 5.59 | 5.40 | 5.18 | 5.26 | 4.81 |
| 5 | 6.28 | 6.13 | 5.82 | 5.95 | 5.48 |
| 6 | 6.81 | 6.63 | 6.31 | 6.46 | 5.91 |
| 8 | 7.92 | 7.70 | 7.32 | 7.47 | 6.81 |

Splash's kernel led from 3 rows on. Now ours is 4% to 9% faster at every size. Two runs before this one, with one form at a time, agree on the order: `narrow` saves 0.04 to 0.21 ms at every size, `wide` 0.14 to 0.29 from 3 rows on, `shared-tiles` 0.06 to 0.11 at 1 and 2 rows and nothing above, and `rounded` nothing alone. `turns2` costs 0.08 to 0.33 ms and went out too.

[The test of the forms](../../../modules/apple-m5-pro/qwen4/compute/tests/expert_forms.rs) passed on the device. Every form but `rounded` kept the bits, `wide` included. Swap stood at 1,346 MB before and after. The raw tables stay on the maintainer's Mac.
