# The first plain step of Qwen4-35B-A3B in LWIE

> **Speeds on this page are provisional.** [Why](../README.md#speed-is-being-measured-again)

Measured on 24 December 2026 for [issue #87](https://github.com/ddonofrio/lwie/issues/87), on the Mac mini with M5 Pro and 24 GiB, macOS 27.2.1. [The plain step](../../../modules/apple-m5-pro/qwen4/plain-step.md) reads one token a pass. [QWEN4-39](../../../.agents/investigations/qwen4-39.md) holds the investigation. The predictions come from commit `c66ced3` and the times from `e8de36c`, whose engine is the same.

## Predictions

The four texts of [the fidelity protocol](../../qwen4-fidelity.md) hold 4,096 scored positions, half code and half prose. LWIE passes, with both counts above their marks.

| Compared with | Same top token | Overlap of the odds | Code, same top / overlap | Prose, same top / overlap |
| --- | ---: | ---: | ---: | ---: |
| Splash, `run-4` | 95.83% | 96.21% | 97.75% / 98.00% | 93.90% / 94.42% |
| [The scalar reference](../qwen4-reference/README.md), int8 keys and values | 96.85% | 96.84% | 98.44% / 98.53% | 95.26% / 95.15% |
| *The mark, 98% of Splash's agreement with itself* | 94.51% | 95.07% | | |

- **A plain 98% is not reached**, as with the scalar reference, which has 95.63% and 96.18% against the same capture.
- **Prose alone is below the mark**, also as with the scalar reference. The rule counts all positions together.
- **The rows differ from the scalar reference by about as much as rounding moves them.** The median error of a row is 2.8% to 3.5% after block 19 and 8.4% to 12.7% after block 35. When the [reference itself was rounded in Splash's ways](../qwen4-reference/README.md#does-rounding-explain-the-rest), it moved 2.5% to 5.2% and 7.7% to 11.4%. No block stands out. An error as small as rounding is not excluded.

[fidelity.json](fidelity.json) has every text, with the first position whose first choice differs, and [rows.tsv](rows.tsv) the errors of the rows. No step lost its pass.

## Time of a step

Milliseconds from the call to the result, medians of 200 steps after 850 tokens of context. The ranges cover three rounds of three cases: a code text, a prose text and the last four tokens repeated.

| Form | Total | On the device |
| --- | ---: | ---: |
| One command | 13.32 to 13.40 | 12.55 to 12.63 |
| One command, again | 13.02 to 13.11 | 12.47 to 12.55 |
| Block 0 starts while the host encodes the rest | **12.76 to 12.82** | 12.51 to 12.58 |
| The host serves each block between two commands | 34.88 to 38.07 | 34.67 to 37.87 |

[Splash's plain step](../../../modules/apple-m5-pro/qwen4/splash-profile.md) takes 15.4 ms, and 13.73 ms on the device as one command without host steps.

- **The comparison is a first bearing.** The two engines did not run side by side. Splash's run began with a store that was still filling, so its step holds some reads. [Issue #95](https://github.com/ddonofrio/lwie/issues/95) compares the engines.
- **These steps read nothing from the SSD.** Every arm reads the same text, so its experts and n-gram rows are in memory. In the fidelity run, which reads each text for the first time, a token took 14.1 to 14.6 ms with 1.1 experts read, and that includes the copy of its scores and rows to a file.
- **The early start is the default.** It is below both arms of one command in all nine rounds, by 0.25 to 0.35 ms against the faster one.
- **The two equal arms differ by 0.24 to 0.33 ms**, always to the same side. The first runs right after the step with the host, and its encoding takes 0.42 ms and not 0.31. That order probably explains it, and it was not tested.
- **The step with the host is far slower than Splash's way.** The device has no command for 22 to 25 ms of it. The cause is not known. The engine uses this form only to repeat a lost pass.
- **Four rows may wait for the recurrent state**, as [QWEN4-48](../../../.agents/investigations/qwen4-48.md) found. Writing it in every step takes 0.28 to 0.33 ms more, and waiting for 16 rows 0.06 to 0.10 ms more.

## Where the time goes

Each part in commands of its own, for the code text. Together they take 13.1 ms.

| Part | Milliseconds |
| --- | ---: |
| Products around the recurrent step and the attention | 4.39 |
| Experts, with their router | 3.76 |
| Mixes of the streams | 2.34 |
| Head and selection | 1.46 |
| Recurrent step | 0.62 |
| Attention | 0.30 |
| N-gram stage and embedding | 0.24 |

The step reads about 2.61 GB, so the device reads 208 GB/s over 12.5 ms, of the 307 GB/s that the machine has.

## What the waits between dispatches cost

After 156 steps that missed no expert, the same dispatches ran again in other ways. Without barriers the outputs are wrong, so only the time counts.

| What runs | Dispatches | Barriers | Milliseconds, median |
| --- | ---: | ---: | ---: |
| The whole step | 522 | 417 | 12.51 |
| The whole step again | 522 | 417 | 12.52 |
| The whole step without barriers | 522 | 0 | 10.10 |
| Without the products of the experts | 402 | 337 | 9.39 |
| The products of the experts alone | 120 | 80 | 2.77 |
| The products of the experts alone, without barriers | 120 | 0 | 2.60 |

- **All waits together take 2.4 ms**, 19% of the step. That is the most that [issue #116](https://github.com/ddonofrio/lwie/issues/116) can win at one row.
- **The expert products take 3.05 ms inside the step** and 2.77 ms alone. The large difference seen in Splash's 8-row cycle does not appear at one row.

[step.tsv](step.tsv) and [waits.tsv](waits.tsv) hold the full tables, and [the development guide](../../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#run-the-plain-step) explains their columns.

## Memory

The store held 8,866 experts. The process reached 17.96 GB in the fidelity run and 18.16 GB in the timing, below the ceiling of 20.03 GB. Swap stayed at 764.75 MB in every sample.

## Conditions

Splash and `lwied` were stopped, and no build ran. Chrome Remote Desktop and WindowServer each used 16% to 28% of one core before and after the timing. After these runs the attention changed its kernel above 1,024 tokens of context, so the last 38 to 49 tokens of each text would now go through it.
