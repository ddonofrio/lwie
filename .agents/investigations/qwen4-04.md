# QWEN4-04 · Is one direct read of a contiguous expert cheaper than stage and repack?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

Splash reads a missed expert into a staging buffer and repacks it on the GPU. A layout file written once from the GGUF holds each expert as one page-aligned extent in the kernel's order, so a miss is one read into the slot. [Record of the place to look](../../modules/apple-m5-pro/qwen4/opportunities.md#2--a-cheaper-miss).

## Evidence

- Frame: [a cheaper miss](../../modules/apple-m5-pro/qwen4/opportunities.md#2--a-cheaper-miss)
- Ticket: [#36](https://github.com/ddonofrio/lwie/issues/36)
- **Missing.** The header of the model file, the SSD read rates and every device measurement.

## History

- 2026-12-23 · Opened with the record written before implementation.
- 2026-12-23 · The maintainer fixed the frame: the baseline is his Splash launch, every setting equals it, fidelity is 98% against Splash. The first design was withdrawn as a restatement of Splash's techniques. The design is split into tasks.

## Next step

The design task writes the full hypothesis record with its prediction and falsifier.
