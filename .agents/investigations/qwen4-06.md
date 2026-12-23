# QWEN4-06 · How few dispatches can a token take, and what do fused mixes save?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

A plain step runs about 560 small dispatches, an estimated 1 to 3 ms of a 9.5 ms token. The question covers one fused kernel per mix, expert passes that expand the stored 4-bit blocks in registers, and sparse attention that reads the int8 pages directly. [Record of the place to look](../../modules/apple-m5-pro/qwen4/opportunities.md#4--the-token-path).

## Evidence

- Frame: [the token path](../../modules/apple-m5-pro/qwen4/opportunities.md#4--the-token-path)
- Ticket: [#38](https://github.com/ddonofrio/lwie/issues/38)
- **Missing.** The header of the model file and every device measurement.

## History

- 2026-12-23 · Opened with the record written before implementation.
- 2026-12-23 · The maintainer fixed the frame: the baseline is his Splash launch, every setting equals it, fidelity is 98% against Splash. The first design was withdrawn as a restatement of Splash's techniques. The design is split into tasks.

## Next step

The design task writes the full hypothesis records with their predictions and falsifiers.
