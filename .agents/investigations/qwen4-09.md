# QWEN4-09 · How short can the time to the first token be with experts on the SSD?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

A prompt block routes nearly every expert of a layer, and 36% of them are on the SSD. The question covers prompt groups processed layer by layer, n-gram rows read ahead from arrival, reuse of the state of a shared prefix, and the image path, which waits for the maintainer. [Record of the place to look](../../modules/apple-m5-pro/qwen4/opportunities.md#6--time-to-the-first-token).

## Evidence

- Frame: [time to the first token](../../modules/apple-m5-pro/qwen4/opportunities.md#6--time-to-the-first-token)
- Ticket: [#40](https://github.com/ddonofrio/lwie/issues/40)
- Related: [issue 30](https://github.com/ddonofrio/lwie/issues/30)
- **Missing.** The long-prompt visit of QWEN4-02.

## History

- 2026-12-23 · Opened with the record written before implementation.
- 2026-12-23 · The maintainer fixed the frame: the baseline is his Splash launch, every setting equals it, fidelity is 98% against Splash. The first design was withdrawn as a restatement of Splash's techniques. The design is split into tasks.

## Next step

The design task writes the full hypothesis records with their predictions and falsifiers.
