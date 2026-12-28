# QWEN4-93 · Can Qwen4 stay within 1 GB of Splash's memory without a loss of speed?

**Status.** Confirmed · **Stage.** Measured, on by default · **Scope.** Qwen4-35B-A3B UD-IQ4_XS with DFlash2 on Apple M5 Pro, 82 to 32,033 tokens · **Opened.** 2026-12-27

## Reason

[Issue #241](https://github.com/ddonofrio/lwie/issues/241). The project allows LWIE 1 GB of memory more than Splash. The comparison of the two engines found 1.35 GB on short prompts and 1.12 GB at 32,000 tokens.

## Explanation

| Field | Record |
| --- | --- |
| Observation | LWIE holds 9,332 experts on a short prompt and Splash 6,614, 4.6 GB more. Everything else takes 3.3 GB less. The process keeps one size at every context, and Splash's grows with keys and values |
| Mechanism | Three tables have a row for each of the 248,320 tokens and take 604 MB, and a pass reads a few rows. Read from their files, they free the memory that has to go, so no expert has to leave the store |
| Prediction | 1. The peak falls by about 0.37 GB on short contexts. 2. The store does not shrink. 3. The rate does not fall, as long as the rows seldom come from the SSD |
| Control | The form before, in the same run and mirrored order |
| Inputs | Whole prompts of 82, 4,037 and 32,033 tokens, two seeds each, replies of up to 1,024 tokens |
| Invariants | The same bits from the embedding. The host adds the links of the draft's guesses in another order, so a guess can differ and a token cannot |
| Falsifier | A longer cycle in paired visits, beyond the spread of equal processes |
| Measurement | Peak footprint of each request, time of a cycle, first token, missing experts, swap |
| Decision | On by default if no length loses. If one does, the maintainer gets both figures |

## Evidence

- Code: [rows from a file](../../modules/apple-m5-pro/qwen4/compute/src/token_rows.rs), [the links on the host](../../modules/apple-m5-pro/qwen4/compute/src/draft/links.rs), [the plan](../../modules/apple-m5-pro/qwen4/compute/src/memory.rs)
- **Results:** [the three runs](../../benchmarks/results/qwen4-memory/README.md)
- **Prediction 1 holds:** 18.78 GB against 19.22 with 434 MB left unused. Splash has 17.87.
- **Prediction 2 holds:** 9,414 slots against 9,332, and at 32,033 tokens 9,361 against 9,088.
- **Prediction 3 failed first and held after a repair.** Cycles took 0.2% to 0.3% longer on short contexts. Threads that start only after a slow read did not change that. With the tables read once after the load, four processes are level in the mean, and the slower one had the most reads from the SSD.
- **When the file cache loses the tables,** cycles take 0.8% to 1.6% longer. [Issue #243](https://github.com/ddonofrio/lwie/issues/243) made another program read 14 GB before every reply. With a lost table read again beside the reply, 0.4% to 0.6% is left in the reply that meets the loss.
- **Missing.** Contexts past 32,033 tokens, and the three copies of a conversation with the tables in the file cache.

## History

- 2026-12-27 · Opened, measured in three runs of 12 processes and turned on by default.
- 2026-12-28 · The cost of a lost file cache measured in 18 processes, and lost tables read again.
- 2026-12-28 · Misses of seven store sizes counted over recorded routes. No other rule of replacement wins lost slots back. The counts gave 8,300 slots a loss of 13% to 16% on code, which the timings below show to be too high.
- 2026-12-28 · [A store of about 8,700 slots](../../benchmarks/results/qwen4-memory/README.md#below-splashs-at-every-length) measured in six processes. The process stays below Splash's, the rate falls by 1.0% to 4.3% and the first token is level. A loan of 700 MB of the image model's room gives 1.2% to 1.5% at 100,000 to 110,000 tokens and nothing below, and one process passed the ceiling by 0.01 GB. A store that waits for the prompt's memory before it grows was left out.
- 2026-12-28 · [About 8,470 slots](../../benchmarks/results/qwen4-memory/README.md#a-store-for-wired-memory-too) timed in three processes: 2.1% to 5.8% less rate, and wired memory level with Splash's, not clearly below.
- 2026-12-28 · [Short prompts and 129,000 tokens](../../benchmarks/results/qwen4-memory/README.md#short-prompts-and-129000-tokens) timed in four processes with 8,700 slots. The process stays below Splash's at both ends and the rate falls by 0.6% to 4.7%. The first token of a short prompt comes 0.03 to 0.07 s later, a cost that the runs with longer prompts did not show.
- 2026-12-28 · The store of about 8,700 slots became the default with [pull request 265](https://github.com/ddonofrio/lwie/pull/265), because the maintainer's goal is to beat Splash on every point, memory included. Wired memory stays 0.22 to 0.44 GB above Splash's.

## Next step

The three copies are timed again under [issue #238](https://github.com/ddonofrio/lwie/issues/238).
