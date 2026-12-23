# QWEN4-03 · Which experts must stay in memory, and how few uses then miss?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

Splash holds 64% of the experts in the launch. On paper each 1% of expert uses that miss costs about 1 ms a token, a tenth of the token's time at 105 tokens/s. Expert use must be strongly skewed, or the launch could not reach its rate. The question is which policy keeps the right set and how neighbors on the SSD and read-ahead lower the remaining misses. [Record of the place to look](../../modules/apple-m5-pro/qwen4/opportunities.md#2--a-cheaper-miss).

## Evidence

- Frame: [a cheaper miss](../../modules/apple-m5-pro/qwen4/opportunities.md#2--a-cheaper-miss)
- Ticket: [#36](https://github.com/ddonofrio/lwie/issues/36)
- **Missing.** A router trace and the Splash miss counters of QWEN4-02.

## History

- 2026-12-23 · Opened with the record written before implementation.
- 2026-12-23 · The maintainer fixed the frame: the baseline is his Splash launch, every setting equals it, fidelity is 98% against Splash. The first design was withdrawn as a restatement of Splash's techniques. The design is split into tasks.

## Next step

The design task writes the full hypothesis record with its prediction and falsifier.
