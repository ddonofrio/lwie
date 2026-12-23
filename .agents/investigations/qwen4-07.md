# QWEN4-07 · Can exact selection of the top 20 prune a 4-bit head?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md). Carries the open question of the [Splash study](../../modules/splash/qwen4.md).

## Explanation

The launch samples from the 20 best tokens. The head is about a seventh of a plain step's bytes and every verified row needs it. The question is whether bounds from the stored block scales let the selector score only the rows that can still be among the 20. [Record of the place to look](../../modules/apple-m5-pro/qwen4/opportunities.md#5--the-output-head).

## Evidence

- Frame: [the output head](../../modules/apple-m5-pro/qwen4/opportunities.md#5--the-output-head)
- Ticket: [#39](https://github.com/ddonofrio/lwie/issues/39)
- **Missing.** The stored format of the head and recorded final hidden rows.

## History

- 2026-12-23 · Opened with the record written before implementation.
- 2026-12-23 · The maintainer fixed the frame: the baseline is his Splash launch, every setting equals it, fidelity is 98% against Splash. The first design was withdrawn as a restatement of Splash's techniques. The design is split into tasks.

## Next step

The design task writes the full hypothesis record with its prediction and falsifier.
