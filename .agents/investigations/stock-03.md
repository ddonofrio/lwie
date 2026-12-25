# STOCK-03 · Compare LWIE with stock llama.cpp from one starting condition

**Status.** Open · **Stage.** Device test · **Scope.** OmniCoder-9B Q8_0 on Apple M5 Pro through the public SDK · **Opened.** 2026-12-25

## Reason

The GPU clock of the test Mac falls under sustained work and recovers with rest. [STOCK-01](stock-01.md) and [STOCK-02](stock-02.md) left this uncontrolled, and STOCK-02 compared values of different days. The maintainer asked in issue [#210](https://github.com/ddonofrio/lwie/issues/210) for the whole set again.

## Explanation

The study runs the current LWIE and stock llama.cpp side by side at every point of STOCK-01, in two rounds, and starts every process under one measuring rule. It also measures the ordinary SDK load.

The prediction is a shorter request for LWIE at every point, except several simultaneous requests with MTP on. There the benchmark driver of LWIE verifies one request at a time and stock verifies them together, so llama.cpp can win. A difference within the distance between the two rounds leaves a point unresolved.

## Evidence

- [Method](../../benchmarks/results/omnicoder-m5-pro-v4/method.md) and [commands](../../benchmarks/results/omnicoder-m5-pro-v4/reproduce.md)
- Development note: [preparation](../notes/2026-12-25-third-benchmark-study.md)
- **Missing.** Every measurement.

## History

- 2026-12-25 · Opened with the schedule, analysis and report generator tested on synthetic values. The measuring rule is not installed.

## Next step

Install the measuring rule in [conditions.py](../../benchmarks/results/omnicoder-m5-pro-v4/protocol/conditions.py), then run the pilot and both rounds.
