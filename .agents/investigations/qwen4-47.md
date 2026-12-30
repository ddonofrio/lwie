# QWEN4-47 · Is the first version of LWIE faster than Splash on Qwen4, with its fidelity and inside the memory ceiling?

**Status.** Confirmed for speed, fidelity and the memory ceiling. The rule on swap fails · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one request at a time · **Opened.** 2026-12-24

## Reason

[Issue #41](https://github.com/ddonofrio/lwie/issues/41) asks for an engine faster than Splash on this Mac with 98% fidelity. [Issue #95](https://github.com/ddonofrio/lwie/issues/95) decides it.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash generates 112.2, 113.1, 101.7 and 104.3 tokens/s on the four prompts of series L ([QWEN4-10](qwen4-10.md)). Its medians moved by up to 3.4 tokens/s between sessions |
| Mechanism | The bets of [issue #54](https://github.com/ddonofrio/lwie/issues/54): fewer waits, more experts in memory, faster expert passes. Competing explanation for a gain: another draft, or replies that are easier to predict. Tokens per cycle and ms per cycle tell them apart |
| Prediction | LWIE's median is above Splash's on each of the four prompts. The design estimates 19.5 to 20 ms a cycle on code against 22.4. This is an estimate and no result |
| Control | Splash 1.9.1 at `4250b866`, launched by `serve.sh` with nothing overridden, 6,614 expert slots |
| Inputs | The prompts of QWEN4-10, 1,024 output tokens, no seed |
| Invariants | Fidelity at the mark of [QWEN4-11](qwen4-11.md) through the passes of the L visits and through the prompt pass. Footprint under 20.03 GB. Swap does not grow |
| Falsifier | One prompt of series L whose 95% interval of the difference reaches zero or lies below it |
| Measurement | [The protocol](../../benchmarks/qwen4-comparison.md): 64 visits for each prompt and engine in eight processes each, paired with neighbors, and up to 192 to a prompt of series L whose interval is too wide. Eight visits for each long prompt, at 4,000, 32,000, 100,000 and 129,000 tokens |
| Decision | All three goals pass: publish. One fails: publish nothing as a default, and report the prompt or rule and the split of a cycle in #54 |

Expected precision, from the baseline: 64 visits show a difference of 2 to 3 tokens/s four times in five on `code`, `prose` and `prose-new`, and 8.5 on `code-new`. A smaller gain on `code-new` can therefore miss the acceptance although it exists. The plan therefore names the smallest lead that it has to show, 6 tokens/s on `code-new` and 4 on the others, and adds up to four blocks of 32 visits while the interval is too wide for that. Eight processes of eight visits replace four of sixteen, and each is paired with its neighbor of the other engine. In a simulation that draws visits from the baseline, with a drift between processes of 0.7 or 1.5 tokens/s and a trend of −0.5 for each process, 400 sessions for each case, this shows those leads in 95% to 100% of the sessions and tells equal engines apart in at most 2%. The pairs matter most with a trend: a lead of 3 on `prose` in eight processes is shown in 67% to 91% with them, and in 27% to 35% without. The peer review asked for the smallest lead and for the pairs, after its own simulation. The simulation was a throwaway script and is not kept. The rule of the report is stricter than the baseline's, because its interval has to satisfy two methods.

## Evidence

- Programs: [versus.py](../../benchmarks/tools/versus.py), [versus_report.py](../../benchmarks/tools/versus_report.py), [their tests](../../benchmarks/tests/test_versus.py)
- Results: [report](../../benchmarks/results/qwen4-m5-pro/report.md), [tables](../../benchmarks/results/qwen4-m5-pro/README.md), [every visit](../../benchmarks/results/qwen4-m5-pro/visits.tsv). They are of commit `0e2ab156`, which joins pull requests, and not of `main`
- Speed, series L, LWIE less Splash in tokens/s: `code` +53.9 (+51.5 to +56.6), `code-new` +64.9 (+61.3 to +71.1), `prose` +33.9 (+31.8 to +35.2), `prose-new` +40.4 (+38.6 to +43.4). On new texts of every length the medians are 19.6% to 62.5% higher
- First token: 50% to 78% less up to 1,024 tokens, level at 4,000 and 100,000, 4.2% less at 32,000 and 1.5% at 129,000
- Fidelity: 95.56% to 95.92% of first choices in the replays and 95.61% in the prompt pass, where the mark is 94.51%
- Memory: LWIE's highest visit is 19.37 GB, under 20.03. Its median peak is 1.35 GB above Splash's on short prompts and at 4,000 tokens, 1.12 at 32,000, 0.39 at 100,000 and 0.05 below at 129,000
- Swap: it grew in 17 of 40 counted processes of LWIE by 0.1 to 4.4 MiB, in a discarded one by 125.9 MiB, and in one of 48 of Splash by 191.3 MiB. The cause is not known: [issue #236](https://github.com/ddonofrio/lwie/issues/236)
- After the last block half of the interval is 4.91 tokens/s on `code-new` (wanted 3.5) and 2.55 on `code` (wanted 2.5)
- **Missing.** The stages `start` and `shipped`, and a run of `main`.

## History

- 2026-12-24 · Opened with the plan, the runner, the checks and the report, before any run.
- 2026-12-24 · Added the stage `start` for a second figure of LWIE, with a file of expert uses that Splash has no counterpart for. The coordinating session decided that the figure without the file decides the acceptance, and that the file sees only the long sessions of issue #49.
- 2026-12-25 · The stage `depth` got the lengths 4,000 and 129,000, and eight processes of each engine in place of three. Before, nothing between 49 and 32,000 tokens was compared, although LWIE changes its attention at 2,051, and nothing reached the full context, where the memory ceiling is tested.
- 2026-12-25 · Added the stage `shipped` after the peer review: LWIE with its default settings against LWIE as compared, on the four long prompts. The comparison turns prefix reuse off, so without it the report would only say in words what the default costs.
- 2026-12-25 · Added the stage `repeat`: three requests to write a text again with a change, in both engines. The coordinating session asked for it, because copied guesses (issue #122) are modeled to pay there and hardly elsewhere. It stands apart from the main figure and decides nothing.
- 2026-12-25 · A trial with one or two visits of each stage ran on the Mac, to find faults. Its figures decide nothing. The first try stopped because the joined engine had no `lwie_details`, so no reply named its seed and passes. With this branch merged into that tree every stage ran, every load of LWIE took its fast expert step, and swap did not move. The trial shows one thing to look at before the series: LWIE read a prompt of 4,000 tokens in 2.8 s and one of 129,000 in 110.8 s, and Splash in 1.4 s and 51.6 s, one visit each ([QWEN4-43](qwen4-43.md)).
- 2026-12-25 · A session on prompts alone, on the joined engine at 3faf4c52, outside the acceptance. First token of LWIE against Splash, medians: 1.76 against 1.60 s at 4,000 tokens and 13.6 against 12.5 at 32,000, where four pairs show no difference, and 45.5 against 42.9 at 100,000, where LWIE is slower by 0.1 to 4.8 s. On short prompts, 16 visits each, 172 against 359 ms at 64 tokens, 283 against 584 at 256 and 500 against 949 at 1,024. The faster prompt kernels closed most of the gap that the trial showed.
- 2026-12-25 · Changed the order of the processes before any run, and added a rest of 60 s before each. Another session found that an engine that starts right after Splash reads 32,000 tokens 0.8 to 1.0 s slower than after LWIE, whichever engine it is, and that three minutes of rest save about 2 s more. In the old order the engines did not start after Splash equally often in each pair.
- 2026-12-25 · Took the rest of 60 s out again and put the runs on the steady testbed: the fan held at its maximum, the clock recorded, and a visit whose clock fell made again. Another session found that heat lowers the clock and that rest alone does not hold it. The figures of the two sessions above were taken without this rule, so the report uses none of them. `depth` got the lengths 64, 256 and 1,024 and a new text for each visit, because a text read before is faster.
- 2026-12-25 · Took the final testbed: it refuses a visit whose mean clock is under 99% of the highest. Its sessions showed that the first long visit of a process takes longer even at a steady clock, most in Splash, which would have favored LWIE at 32,000 tokens. Each process of `depth` now warms up with a text of that length.

- 2026-12-27 · Ran `depth`, `main` with its four added blocks, `repeat` and the fidelity passes. The rule on swap was not loosened after the result.
- 2026-12-28 · Ran the short final series with the default settings, commit `b2469a75`: 24 counted processes and 382 replies, none refused. LWIE is behind only in memory: 0.81 to 0.96 GB more on short prompts, 0.99 at 32,000 tokens, 0.39 at 100,000. The second turns were repeated on `7fdbea4a8`, which keeps the model's own tokens for a reply that comes back as text. [Report](../../benchmarks/results/qwen4-beside-splash/report.md).
- 2026-12-29 · Prepared the series of the beta: eight replies at 100,000 and 129,000 tokens and at the second turns, the counts of LWIE from its control socket, the fidelity of the measured commit on the usual texts and after 32,000 tokens, and new text apart from repeated text by a rule set before the run. [Plan](../../benchmarks/results/qwen4-beside-splash-v2/plan.json).
- 2026-12-30 · Ran the series of the beta on `49b680a8`. LWIE is ahead at every point of speed up to 129,000 tokens, and fidelity passes. Its process peaks at most 0.83 GB above Splash's. [Report](../../benchmarks/results/qwen4-beside-splash-v2/report.md).

## Next step

None for this comparison. A later version needs a new series.
