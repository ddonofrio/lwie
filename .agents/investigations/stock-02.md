# STOCK-02 · Compare the current LWIE with 0.0.1 and stock llama.cpp

**Status.** Open · **Stage.** Device test · **Scope.** OmniCoder-9B Q8_0 on Apple M5 Pro through the public SDK · **Opened.** 2026-12-23

## Reason

The maintainer asked in issue [#57](https://github.com/ddonofrio/lwie/issues/57) for the v0.0.1 report on the current version, with a comparison against v0.0.1. It follows [STOCK-01](stock-01.md), which asks for a new ID for each new version.

## Explanation

The current version adds changes to prompt processing and serves the model's own prediction head by default. The study repeats the STOCK-01 matrix in two rounds. It reuses the published llama.cpp and LWIE 0.0.1 values, and measures LWIE 0.0.1 again at four control points to verify that the machine still reproduces them. It also measures the ordinary SDK load. Two rounds describe the values and leave confidence intervals out of scope.

The prediction is a shorter request at every length for the ordinary load against v0.0.1. A change within the control limits, 3% with MTP off and 5% with MTP on, leaves that length unresolved. A longer request refutes the prediction there.

## Evidence

- [Method](../../benchmarks/results/omnicoder-m5-pro-v3/method.md) and [commands](../../benchmarks/results/omnicoder-m5-pro-v3/reproduce.md)
- Development note: [preparation](../notes/2026-12-23-second-benchmark-study.md)
- Parallel driver for later versions: [install.py](../../benchmarks/results/omnicoder-m5-pro-v3/parallel/install.py), written against the prefix reuse branch of pull request #33
- [Report](../../benchmarks/results/omnicoder-m5-pro-v3/README.md) and [evidence](../../benchmarks/results/omnicoder-m5-pro-v3/data/evidence/release.json)
- **Missing.** llama.cpp and complete LWIE 0.0.1 values from the machine conditions of the new rounds.

## History

- 2026-12-23 · Opened with the schedule, limits and report generator frozen before any measurement.
- 2026-12-23 · The parallel driver was ported and type-checked for the Mac target. The pilot gained one prompt of 110,000 tokens, because the automatic choice of eight shared blocks had no device check. No measurement yet.
- 2026-12-24 · Shared block counts of each arm and the state of the published llama.cpp memory added to the method, from the engine at `b3a28d4` and the v0.0.1 ledgers.
- 2026-12-24 · Both rounds completed at `c079d8c`: 110 processes, no exclusion and no failure. The 10K conversation with fixed-depth MTP diverges from stock, as in STOCK-01. Every other output matches.
- 2026-12-24 · **The control points failed.** 13 of 48 checks of LWIE 0.0.1 lie outside their limit, all of them faster than published, in prefill (up to 10.7%) and in the request time that contains it. Every generation check passes. The cause is unknown. Published prefill and request times therefore favour the new version, and the comparisons that use them stay unverified.
- 2026-12-24 · Fixed-depth MTP generates more slowly than in 0.0.1 at long context: 56.6 against 72.3 tokens/s at 100K, measured in the same rounds with equal draft counts. The likely cause is the reader change of [SPLASH-04](splash-04.md), which leaves out the matrix attention reader when a head is loaded to keep outputs equal to plain steps. No run isolates it.
- 2026-12-24 · The maintainer chose to publish these rounds. The report and the README state the shift beside the comparisons. The repeat round is ready and has not run.
- 2026-12-24 · Peer review: against the published values the gain over 0.0.1 also contains the machine shift. In the same rounds, with MTP off, prefill gains 3 to 4% at the four control points. The ordinary load takes 22.5% less time at 100K, not 27.6%. The report and the README now lead with [these values](../../benchmarks/results/omnicoder-m5-pro-v3/README.md).
- 2026-12-25 · Correction: the MTP acceptance table of the report had Proposed and Accepted exchanged, and Verifications and Bonuses. The [generator](../notes/2026-12-25-draft-acceptance-columns.md) now reads the counts by name. The summary and the figures were correct.
- 2026-12-25 · The maintainer withdrew the speed report, because the GPU clock depends on what ran before a process. [Withdrawal](../notes/2026-12-25-withdraw-speed-reports.md) The data and the output checks stay. The clock is a likely cause of the failed control points, which no run isolates.
- 2026-12-29 · The reader is a cause: with the matrix one, drafted replies at 100,000 tokens go from 66.6 to 89.7 tokens/s ([ATTN-04](attn-04.md)).

## Next step

Measure llama.cpp and LWIE 0.0.1 again beside control points of the current version, when an exact comparison of prompt and request time is needed. A matrix reader equal to the chunked one bit for bit, the lead that SPLASH-04 names, could return the lost generation speed at long context.
