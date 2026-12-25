# QWEN4-43 · Can LWIE read a Qwen4 prompt as fast as Splash?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, one prompt at a time · **Opened.** 2026-12-24

## Reason

[Issue #91](https://github.com/ddonofrio/lwie/issues/91) builds the prompt pass from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). Splash gives its first token after 12.56 s at 32,000 tokens and after 40.82 s at 100,000 ([the baseline](../../benchmarks/results/qwen4-splash-baseline/README.md)). The goal is to equal it.

## Explanation

| Field | Record |
| --- | --- |
| Observation | 32,000 tokens in 12.56 s are 0.39 ms a token. A group of four chunks of 2,048 tokens may then take 3.2 s |
| Mechanism | Every token is known, so each block runs over all the rows of a group before the next. A matrix is decoded once for many rows, an absent expert is read once for the group, and the host reads the experts of the next part while the device computes. Competing explanation: the memory traffic of the rows, and not that of the weights, sets the time, and then wider chunks do not help |
| Prediction | The device waits less than 5% of the time for the SSD with four chunks. Chunks of 2,048 rows beat 1,024 and are within 5% of 4,096 |
| Limit of the gain | None is claimed. Equal to Splash at 32,000 and 100,000 tokens |
| Control | Splash's times for the same prompts, and plain steps of LWIE for the results |
| Inputs | The prompts of [issue #42](https://github.com/ddonofrio/lwie/issues/42) with about 1,000, 8,000, 32,000 and 100,000 tokens, and the texts of [issue #43](https://github.com/ddonofrio/lwie/issues/43) |
| Invariants | Keys, values, the recurrent state and the final rows equal those of plain steps within the limits of the kernels. The footprint stays under 20.03 GB and swap does not grow |
| Falsifier | The first token at 32,000 tokens takes longer than 12.56 s by more than the spread of the repetitions |
| Measurement | Host time to the first token, tokens a second, bytes read, peak footprint, and the time in which the device had no command. Arms: chunks of 1,024, 2,048 and 4,096 rows, groups of 1, 2 and 4 chunks, product tiles of 32, 64 and 128 rows, rooms of the reads, reads ahead of the routes and after them, n-gram reads sorted and not, priming off, with the experts of the pass, and with a second read |
| Decision | The fastest arm that passes the fidelity mark becomes the default. An arm that wins only for some lengths is used only for those |

Past 2,051 tokens a row chooses among the blocks of its history as in [issue #92](https://github.com/ddonofrio/lwie/issues/92), so its times are comparable with Splash's. Operands in FP16 are left for the case that BF16 fails the fidelity gate.

The scores of that choice grow with the history, and every row of a prompt pays them. Summed over a prompt, by arithmetic and not by a run of one, the first form of the scores (0.38 ms a row for the ten blocks at 32,000 tokens) takes about 6 s at 32,000 tokens and 60 s at 100,000, which is more than Splash's whole first token there. The form of [QWEN4-64](qwen4-64.md) takes 0.059 ms a row for 64 rows, measured alone, so about 1 s and 9 s.

## Evidence

- Code: [the prompt pass](../../modules/apple-m5-pro/qwen4/compute/src/prompt/mod.rs) and [how it works](../../modules/apple-m5-pro/qwen4/prompt-pass.md)
- [The report](../../benchmarks/results/qwen4-prompt/README.md), measured on the Mac mini at `e14b793d`:
  - Fidelity by the prompt route passes: 95.68% of first choices and 96.16% of the odds, against 94.51% and 95.07%.
  - The falsifier holds. The first token at 32,000 tokens takes 23.3 s, against Splash's 12.56. At 4,000 it takes 2.69 s, and at 99,000 80.3 with every stage timed apart.
  - The first prediction holds: the device waits for the SSD under 0.1% of the time. The second holds too: chunks of 2,048 rows beat 1,024 by 7% and are 0.9% behind 4,096.
  - The kernels set the time, not the memory traffic of the weights: groups of one chunk read the experts four times as often and lose 0.3%.
- [With the faster kernels](../../benchmarks/results/qwen4-prompt/README.md#with-the-faster-kernels) of issues 169 to 173 and 175, at `d5bed4d7`:
  - The first token at 32,000 tokens takes 15.8 s against 22.9 with the first kernels in the same process. At 99,000 it takes 52.4 s, one visit. Splash takes 12.56 s, and 40.82 s at 100,000, so the falsifier still holds.
  - Fidelity by the prompt route passes: 95.34% of first choices and 96.12% of the odds.
  - The products of the recurrent blocks are the largest stage, 3.6 of 16.0 s at 32,000 tokens.
- Fidelity past 2,051 tokens: [the report](../../benchmarks/results/qwen4-long-context/README.md)
- **Missing.** The pass beside Splash in one session, the n-gram reads alone, and priming in a cold store.

## History

- 2026-12-24 · Opened before the first run.
- 2026-12-25 · The pass agrees with the scalar reference and with plain steps on a small made model, in an emulation of the device on Linux. The faster scores of QWEN4-64 are in.
- 2026-12-25 · First run on the Mac mini. Fidelity passes, and the time is about twice Splash's.
- 2026-12-25 · The faster kernels are together and on. The time at 32,000 tokens is 1.25 times Splash's.

## Next step

Find the 3.2 s that are missing at 32,000 tokens, first in the products of the recurrent blocks ([QWEN4-74](qwen4-74.md)) and in the values of the attention ([QWEN4-75](qwen4-75.md)). Then time the pass beside Splash in one session.
