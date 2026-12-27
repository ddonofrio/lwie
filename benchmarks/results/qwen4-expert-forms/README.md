# Forms of the expert products

> **Speeds on this page are provisional.** [Why](../README.md#speed-is-being-measured-again)

Measured on 25 December 2026 for [issue #130](https://github.com/ddonofrio/lwie/issues/130), on the Mac mini with M5 Pro and 24 GiB. [The note on the expert pass](../../../modules/apple-m5-pro/qwen4/expert-pass.md#what-may-close-the-gap) explains each form, and [QWEN4-67](../../../.agents/investigations/qwen4-67.md) holds the investigation.

## On the joined engine

The decision rests on this run. `verify_pass experts` at `2480f4b1`, a tree that joins the open Qwen4 pull requests of that night, so it has the later router, mixes and dense products. Three texts from token 500 on, 92 to 100 passes for each cell, every form on the same pass, only passes with every expert in memory. Median device time that a form saves, in milliseconds, one figure for each text.

| Form | 1 row | 2 rows | 3 rows | 4 rows | 8 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| *Whole pass before* | *12.15, 12.15, 12.10* | *14.15, 13.94, 13.86* | *15.97, 15.57, 15.41* | *16.78, 16.49, 16.11* | *19.82, 19.45, 18.64* |
| *The same again* | *-0.02, 0.00, -0.06* | *0.04, -0.01, 0.00* | *0.01, -0.01, -0.05* | *-0.02, -0.06, -0.06* | *-0.01, -0.06, -0.04* |
| `narrow` | 0.06, 0.07, 0.05 | 0.17, 0.12, 0.15 | 0.14, 0.12, 0.10 | 0.12, 0.10, 0.06 | 0.14, 0.05, 0.11 |
| `narrow`, `wide` | 0.03, 0.04, 0.04 | 0.15, 0.14, 0.14 | 0.38, 0.37, 0.38 | 0.36, 0.31, 0.40 | 0.43, 0.38, 0.40 |
| `narrow`, `wide`, `ahead` | 0.17, 0.18, 0.21 | 0.24, 0.14, 0.19 | 0.50, 0.42, 0.45 | 0.50, 0.44, 0.46 | 0.54, 0.48, 0.48 |
| **The same and `rounded`, the default** | **0.21, 0.22, 0.22** | **0.27, 0.28, 0.26** | **0.58, 0.49, 0.50** | **0.55, 0.48, 0.55** | **0.68, 0.60, 0.57** |

`rounded` changes bits, so it had to pass [the fidelity gate](../../qwen4-fidelity.md). Against Splash over 4,096 positions, first choices and odds, with marks of 94.51% and 95.07%:

| Rows | Without `rounded` | With it | Result |
| ---: | ---: | ---: | --- |
| 1 | 96.17% / 96.18% | 95.87% / 96.22% | Pass |
| 2 | 95.75% / 96.08% | 95.70% / 96.08% | Pass |
| 4 | 95.46% / 96.15% | 95.34% / 96.03% | Pass |
| 8 | 95.85% / 96.06% | 95.97% / 96.11% | Pass |

**The shared expert in tiles is out of the kernel.** One run set it beside a plain copy of the same matrices, because a copy alone could change the time. Milliseconds that the order saves against the default, three texts, and the copy in the file's order:

| Arm | 1 row | 2 rows | 4 rows | 8 rows |
| --- | ---: | ---: | ---: | ---: |
| *The default again* | *-0.02, -0.01, -0.03* | *-0.05, 0.04, -0.03* | *0.02, 0.03, -0.04* | *-0.01, 0.05, 0.06* |
| Copy in the file's order | -0.02, -0.01, 0.00 | -0.03, -0.04, -0.02 | -0.02, 0.00, -0.03 | -0.02, -0.01, 0.00 |
| Copy in tiles | -0.08, -0.09, -0.01 | 0.05, 0.12, 0.06 | 0.05, 0.09, 0.03 | -0.02, 0.09, 0.07 |

It wins at 2 and 4 rows and loses at one, on every text. Every size reads the same matrices. A second copy would take 134 MB, the room of 79 experts. So two more kernels tried to stop the loss at one row: they leave out the early load of `ahead` for the shared expert, either at one row only or at every size. The run of 25 December at `45ec8830`, 100 passes for each cell, on an engine that also has the short mixes of [issue #161](https://github.com/ddonofrio/lwie/issues/161):

| Arm | 1 row | 2 rows | 4 rows | 8 rows |
| --- | ---: | ---: | ---: | ---: |
| *The default again* | *-0.01, -0.05, 0.04* | *0.01, 0.02, -0.01* | *-0.07, -0.01, -0.04* | *0.00, 0.01, -0.02* |
| Tiles | -0.08, -0.08, -0.07 | 0.09, 0.08, 0.11 | 0.01, 0.07, 0.05 | -0.01, -0.03, -0.01 |
| Tiles, without the early load at one row | -0.05, -0.11, -0.05 | 0.07, 0.07, 0.08 | 0.00, 0.06, 0.05 | 0.05, 0.03, 0.01 |
| Tiles, without the early load at every size | -0.03, -0.09, -0.03 | 0.07, 0.07, 0.08 | 0.00, 0.09, 0.07 | 0.00, 0.02, 0.03 |

Every one loses at one row on every text. A second copy for 2 to 4 rows would gain 0.05 to 0.1 ms there and take 79 experts, 0.9% of the slots, from every pass. Whether that pays is not measured. The gain is under 1% of a pass at best, so the kernel in the file's order stays alone.

Swap stood at 1,206 MB before and after.

## Before the later pieces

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
- `rounded` gives 0.12 of the 0.54 ms at 4 rows and 0.2 to 0.3 of the 0.71 at 8. It rounds the outputs once more, so it had to pass the fidelity gate first.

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
