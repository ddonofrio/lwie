# STOCK-02 · Compare the current LWIE with 0.0.1 and stock llama.cpp

**Status.** Open · **Stage.** Analysis · **Scope.** OmniCoder-9B Q8_0 on Apple M5 Pro through the public SDK · **Opened.** 2026-12-23

## Reason

The maintainer asked in issue [#57](https://github.com/ddonofrio/lwie/issues/57) for the v0.0.1 report on the current version, with a comparison against v0.0.1. It follows [STOCK-01](stock-01.md), which asks for a new ID for each new version.

## Explanation

The current version adds changes to prompt processing and serves the model's own prediction head by default. The study repeats the STOCK-01 matrix in two rounds. It reuses the published llama.cpp and LWIE 0.0.1 values, and measures LWIE 0.0.1 again at four control points to verify that the machine still reproduces them. It also measures the ordinary SDK load. Two rounds describe the values and leave confidence intervals out of scope.

The prediction is a shorter request at every length for the ordinary load against v0.0.1. A change within the control limits, 3% with MTP off and 5% with MTP on, leaves that length unresolved. A longer request refutes the prediction there.

## Evidence

- [Method](../../benchmarks/results/omnicoder-m5-pro-v3/method.md) and [commands](../../benchmarks/results/omnicoder-m5-pro-v3/reproduce.md)
- Development note: [preparation](../notes/2026-12-23-second-benchmark-study.md)
- Parallel driver for later versions: [install.py](../../benchmarks/results/omnicoder-m5-pro-v3/parallel/install.py), written against the prefix reuse branch of pull request #33
- **Missing.** Every device measurement.

## History

- 2026-12-23 · Opened with the schedule, limits and report generator frozen before any measurement.
- 2026-12-23 · The parallel driver was ported and type-checked for the Mac target. The pilot gained one prompt of 110,000 tokens, because the automatic choice of eight shared blocks had no device check. No measurement yet.
- 2026-12-24 · Shared block counts of each arm and the state of the published llama.cpp memory added to the method, from the engine at `b3a28d4` and the v0.0.1 ledgers.

## Next step

Once the Qwen3.5 changes are in `main`, run the study tests on that revision, then the pilot and both rounds before the machine is used for Qwen4.
