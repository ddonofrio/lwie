# STOCK-01 · Compare loaded LWIE 0.0.1 with stock llama.cpp

**Status.** Inconclusive · **Stage.** Device test · **Scope.** OmniCoder-9B Q8_0 on Apple M5 Pro through the public SDK · **Opened.** 2026-12-20

## Reason

Issues [#8](https://github.com/ddonofrio/lwie/issues/8) and [#9](https://github.com/ddonofrio/lwie/issues/9) asked for a strict per-run benchmark and the full comparison matrix behind the eleven planned figures.

## Explanation

Both engines served the same greedy requests with 1,024 output tokens at 131,072 positions, with first use and native reset reported separately. Stock llama.cpp was pinned at `7b923e60af99239b876f33c192b736623ab573cf`.

- 10K code, eight matched rounds, MTP on: a median request took 23.687 s in llama.cpp and 19.063 s in LWIE. Generation ran at 77.534 and 88.635 tokens/s.
- 110K code, one round: 243.484 s and 150.747 s. Generation ran at 41.301 and 69.975 tokens/s.
- The maintainer shortened the campaign after 228 visits. Only the 10K and 20K coding cases keep eight rounds. Every other cell is a single descriptive observation.

The entry is Inconclusive as a whole because the per-comparison decisions are mixed. The [summary](../../benchmarks/results/omnicoder-m5-pro-v2/data/results/summary.json) holds 600 decision fields: 468 exploratory, 75 inconclusive, 42 confirmed, 11 rejected and 4 control. Read the decision of the specific comparison before citing a speedup.

## Evidence

- [Report](../../benchmarks/results/omnicoder-m5-pro-v2/README.md), [method](../../benchmarks/results/omnicoder-m5-pro-v2/method.md) and [reproduction](../../benchmarks/results/omnicoder-m5-pro-v2/reproduce.md)
- [Benchmark protocol](../../benchmarks/README.md)
- Development notes: [study closure](../notes/2026-12-21-omnicoder-v0-0-1-benchmarks.md), [adapters](../notes/2026-12-20-native-measurements.md)
- Pull request [#18](https://github.com/ddonofrio/lwie/pull/18)
- **Missing.** Replication above 20K. The measured version is 0.0.1. [STOCK-02](stock-02.md) compares 0.5.0-alpha with these values.

## History

- 2026-12-20 · Opened with the protocol for issue #8.
- 2026-12-21 · Closed for v0.0.1 with the shortened schedule. Mixed decisions, recorded as Inconclusive at study level.
- 2026-12-23 · Backfilled into the journal.
- 2026-12-24 · STOCK-02 ran v0.0.1 again at four points. Generation matched. Prefill was up to 10.7% faster, for an unknown reason.
- 2026-12-25 · The maintainer withdrew the speed report, because the GPU clock depends on what ran before a process. [Withdrawal](../notes/2026-12-25-withdraw-speed-reports.md) The data and the output checks stay. The speed decisions of this entry need the repeated measurement.

## Next step

Repeat the cells above 20K with eight matched rounds on an idle M5 Pro before claiming a speedup there. Reopen with a new ID for each new LWIE version or stock revision. [PARALLEL-01](parallel-01.md), [PARITY-01](parity-01.md), [ENERGY-01](energy-01.md) and [MTP-01](mtp-01.md) follow findings of this study. [STOCK-02](stock-02.md) repeats it on a later version.
