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
- 2026-12-28 · [The price of a peak below Splash's](../../benchmarks/results/qwen4-memory/README.md#below-splashs-at-every-length) worked out from recorded runs: 135 to 679 slots by the length of the context. `Options::grow_under` written against the short peak at the end of a prompt. The Mac has not run either.
- 2026-12-28 · Misses of seven sizes counted over recorded routes. About 8,700 slots cost an estimated 6% to 9% on code and 1% to 4% on other texts. About 8,300 would lose the lead over Splash on code at 100,000 tokens, so that size is not timed. No other rule of replacement wins the slots back.

## Next step

Run arm `b` of [steady_turns.py](../../benchmarks/results/qwen4-prefix-reuse/steady_turns.py), whose process stays below Splash's, against `a` at 4,000, 32,000 and 100,000 tokens, and `grow-under` of `plain_step prompt` against `best` at 100,000. The maintainer decides whether the smaller store becomes the default.

Time the three copies again under [issue #238](https://github.com/ddonofrio/lwie/issues/238).
