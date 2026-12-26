# STOCK-03 · Compare LWIE with stock llama.cpp from one starting condition

**Status.** Confirmed · **Stage.** Device test · **Scope.** OmniCoder-9B Q8_0 on Apple M5 Pro through the public SDK · **Opened.** 2026-12-25

## Reason

The GPU clock of the test Mac falls under sustained work and recovers with rest. [STOCK-01](stock-01.md) and [STOCK-02](stock-02.md) left this uncontrolled, and STOCK-02 compared values of different days. The maintainer asked in issue [#210](https://github.com/ddonofrio/lwie/issues/210) for the whole set again.

## Explanation

The study runs the current LWIE and stock llama.cpp side by side at every point of STOCK-01, in two rounds, and starts every process under one measuring rule. It also measures the ordinary SDK load.

The prediction is a shorter request for LWIE at every point, except several simultaneous requests with MTP on. There the benchmark driver of LWIE verifies one request at a time and stock verifies them together, so llama.cpp can win. A difference within the distance between the two rounds leaves a point unresolved.

## Evidence

- [Method](../../benchmarks/results/omnicoder-m5-pro-v4/method.md) and [commands](../../benchmarks/results/omnicoder-m5-pro-v4/reproduce.md)
- Development note: [preparation](../notes/2026-12-25-third-benchmark-study.md)
- [Report](../../benchmarks/results/omnicoder-m5-pro-v4/report.md) and [evidence](../../benchmarks/results/omnicoder-m5-pro-v4/data/evidence/release.json)

## History

- 2026-12-25 · Opened with the schedule, analysis and report generator tested on synthetic values. The [steady testbed](../../benchmarks/tools/steady.py) is the measuring rule.
- 2026-12-26 · Both rounds completed at `a79cfe8e`: 166 processes, none refused, with the clock at its maximum. The rounds differ by at most 1.5% in request time.
- 2026-12-26 · **The prediction holds.** With one coding request LWIE takes less time at every prompt length: 9% to 34% less with MTP off, where generation is 4% to 12% faster, and 19% to 39% less with MTP on, where it is 11% to 29% faster. The prompt gives the rest. The ordinary load takes 33% to 46% less than llama.cpp with MTP at a depth of four, the only depth measured. With MTP on, two requests of 10K take 3% less, four are level and eight take 23% more. Aggregate generation is also slower than stock with MTP off at eight requests (-15%) and with MTP on at two requests of 50K (-7%), where the request still ends sooner because of the prompt. The 10K conversation diverges from stock at token 770 with MTP on, as in the earlier studies.

## Next step

With MTP on, a joint pass for several requests would address the driver, which verifies one request at a time. With MTP off LWIE already uses a joint pass, so its slower generation at eight requests has another cause, which is open. [PARALLEL-01](parallel-01.md) lists the candidates and the profile that would separate them.
