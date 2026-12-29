# Prepare the comparison of LWIE and Splash on Qwen4

[Issue #95](https://github.com/ddonofrio/lwie/issues/95) decides whether the first Qwen4 version meets its goal. This change adds what could be written before the engine generates: [the protocol](../../benchmarks/qwen4-comparison.md), [the runner](../../benchmarks/tools/versus.py) and [the report](../../benchmarks/tools/versus_report.py). The engines ran under them on 26 and 27 December: [the report](../../benchmarks/results/qwen4-m5-pro/report.md).

## Choices

- **The daemon hands out what the module reports.** With `lwie_details`, `lwie_result` carries the seed, the counters and the passes of a reply. The replay of the fidelity check needs the passes, and only the program of issue #90 had them. The module lists them on request only, because a long reply has tens of thousands. The recorder moved from that program into the compute library.
- **LWIE's requests carry `lwie_details`, and Splash's do not.** It adds a token ID to each event and one larger event at the end, so its cost can only count against LWIE.
- **A difference needs both methods.** Its interval covers that of the bootstrap and that of Student's t. The baseline took the wider one for a single median.
- **The highest visit decides the memory goal.** The baseline gives medians of three processes.
- **Splash's seeds cannot be compared.** The issue asks that two visits report different seeds in each engine. Splash draws one for each request and does not report it, so its check compares the texts.
- **Four replays.** A reply is as long as a reference text, so one replay uses four of the 256 L visits. Four take their replies from different processes.

- **A short final series with the default settings.** The long one measured a commit that joins pull requests, with prefix reuse off. [The second](../../benchmarks/results/qwen4-beside-splash/report.md) of 28 December measured the code of `main` as a user gets it, with 4 to 8 replies for each point. It decides no acceptance.
- **A number stands at its own height in the charts.** Above the thin line, LWIE's 0.10 s read as 0.29 on the axis. The second turn shows every reply, because the median of a process hides a slow one.

## Validation and open work

[The tests](../../benchmarks/tests/test_versus.py) run both stages against stand-ins that listen on real sockets, and stop a run for a small store and for a repeated seed. The runner also loaded the test module in the real `lwied` on Linux and read a reply. The report calls equal engines different in at most 5 of 100 simulated sessions.

**Dry run, no result about LWIE.** On Linux a stand-in for `lwied` answered all 521 visits of the plan, its warm-ups and its checks at 95 tokens/s, with replies of 32 tokens. Splash's side were the 512 main visits and 9 long ones recorded for issue #42, reduced on the Mac to one line each. The report came out whole and says that the version fails, on each of the four prompts. For Splash it gives the medians, ranges, intervals and corrected cycles that the baseline publishes, from the same visits by other code.

Not run: the stages `start` and `shipped`, in [QWEN4-47](../investigations/qwen4-47.md). The bets wait for their tickets.
