# QWEN4-08 · How many more experts fit in this machine's 24 GiB?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

The launch holds an estimated 16 to 17 GB of model in 24 GiB and 64% of the experts. Splash reports 11% to 23% more decode for each further GiB of expert store. The question is a fixed byte map for this one machine: what macOS needs here, key/value pages lent to experts until the context needs them, the draft and the projector held only while used, and a lossless packing of the expert codes. [Record of the place to look](../../modules/apple-m5-pro/qwen4/opportunities.md#1--more-experts-in-memory).

## Evidence

- Frame: [more experts in memory](../../modules/apple-m5-pro/qwen4/opportunities.md#1--more-experts-in-memory)
- Ticket: [#35](https://github.com/ddonofrio/lwie/issues/35)
- **Missing.** The header of the model file, the machine constants and the Splash counters of QWEN4-02.

## History

- 2026-12-23 · Opened with the record written before implementation.
- 2026-12-23 · The maintainer fixed the frame: the baseline is his Splash launch, every setting equals it, fidelity is 98% against Splash. The first design was withdrawn as a restatement of Splash's techniques. The design is split into tasks.

## Next step

The design task writes the full hypothesis records with their predictions and falsifiers.
