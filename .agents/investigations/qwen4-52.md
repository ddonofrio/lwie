# QWEN4-52 · Which ways to guess are worth their time, on recorded texts?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, sampled and greedy replies of 1,024 tokens, times from isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #121](https://github.com/ddonofrio/lwie/issues/121), from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). The Mac mini runs one measurement at a time. The way a cycle guesses is host logic, so the records of [QWEN4-16](qwen4-16.md) can score it without the device.

## Explanation

| Field | Record |
| --- | --- |
| Observation | `drafts.py` counts 2.63 tokens per pass for a chain of seven and 3.00 for the best tree of 16 rows, both with fixed shapes and free rows. The loop of [QWEN4-42](qwen4-42.md) chooses its rows and has never run on real odds |
| Mechanism | The replay runs the loop's own code. It draws the guesses and the tests under the condition that they give the recorded text, so its cycles are distributed as those of a request that gave that text. A table gives the time of a pass by its rows |
| Prediction | 1. Fixed shapes give the tokens per pass of `drafts.py`. 2. Any number of rows beats a size chosen before the draft by 1% or more. 3. A higher floor for the second row gains less than 1%. 4. Leftover guesses and skipped runs of the draft gain less than 2%, and may gain nothing. 5. The block's choice of the first guess and switching drafts gain less than 2% after their memory is paid |
| Control | The loop as it is in PR #114, with four children and every candidate, on the same texts and blocks of text |
| Inputs | The four sampled and four greedy replies of QWEN4-16, the target's odds along them and the scores of both drafts after each of their 16 candidates |
| Invariants | The tokens of every cycle are those of the text. A row never depends on the draws of its own children |
| Falsifier | For the tool: a difference from `drafts.py` beyond the noise, or tokens and rows per cycle on the Mac that differ from the modeled ones. For an idea: a gain under the limit of its ticket |
| Measurement | Modeled milliseconds per token, 95% intervals from blocks of 128 tokens, and the same arms with two time tables, dense products at once and each waiting for the one before |
| Decision | An idea gets a ticket, or a place in the loop, only if it gains with both tables. The Mac has the last word |

## Evidence

- Code: [the replay](../../modules/apple-m5-pro/qwen4/compute/src/speculation/replay.rs) and [its program](../../modules/apple-m5-pro/qwen4/compute/examples/replay.rs), [the draft's scores after every candidate](../../benchmarks/draft_lattices.py), [the record](../../benchmarks/replay_record.py), [the report](../../benchmarks/replay_report.py)
- Tests: [cycles that wrote a text against its replay](../../modules/apple-m5-pro/qwen4/compute/tests/replay.rs)
- [Every arm with its scores](../../modules/apple-m5-pro/qwen4/guessing.md#every-arm), the losing ones included, and [the check against drafts.py](../../modules/apple-m5-pro/qwen4/guessing.md#check-of-the-tool)
- Records: `records.tgz`, 70,120,196 bytes, SHA-256 `8c811e2889a05fe4751b36c078e885426d46704ff7a2c2dbc01e7d9d4f60bc05`, copied from the Mac mini, and `replay-records.tgz`, packed from them, SHA-256 `b24b465621244ebef7b97e32691ffd4b9198753bc122617cfebbe85ecffccc41`. Both are in the project's files and not in the repository
- [Replies that repeat](../../modules/apple-m5-pro/qwen4/guessing.md#copied-guesses). Their record `repeats.tgz`, 12,356,402 bytes, SHA-256 `61255fc18a2f3d897ba55a3e9ccca084b1b6e1f19e92ba605fe022fb24a08dd0`, stays on the Mac mini
- **Copied guesses on the device:** +38% on one edit request, sampled, 4 visits an arm. Prose edits and temperature 0 were not timed

| Prediction | Result, modeled |
| --- | --- |
| 1. Fixed shapes as in `drafts.py` | Held, within 0.002 tokens per pass |
| 2. Any number of rows beats a size chosen first by 1% | **Failed.** They differ by at most 0.2% |
| 3. A higher floor for the second row gains under 1% | Held for one fixed floor on every row, +0.9% at most. A floor for the second row alone was not scored |
| 4. Leftover guesses and skipped runs gain under 2% | Held. They lose up to 11% and never gain |
| 5. The block's first guess and switching gain under 2% after their cost | Held for switching. The block gives 1.5% to 3.3% before its cost, which is not measured |

Not predicted: the loop's chances were wrong when sampling. Chances by the place of the child give 4.3% to 5.4% more speed.

## History

- 2026-12-24 · Opened with the tool. One count was made before this entry, because issue #122 waits for it: how often the last tokens of a text occurred earlier in it. It is in the note of this work.
- 2026-12-24 · All arms scored. The new chances went to the loop's branch, #124 was closed without a build, and the first copied tokens got start values for sampling.
- 2026-12-25 · Six replies that repeat recorded on the Mac mini and scored there. A fourth request was left out, because prompt and reply passed the 2,050 tokens that the capture takes. The capture also fails on a text that ends with the token of the turn's end, so that token was dropped.
- 2026-12-25 · New rate of 0.14 for the faster passes. The switch won on the device too.

## Next step

None here. Issue 95 compares edits with Splash.
