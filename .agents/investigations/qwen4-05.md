# QWEN4-05 · How should speculation run on a mixture of experts at temperature 1.0?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, 24 GiB · **Opened.** 2026-12-23

## Reason

Raised by the Qwen4 design [QWEN4-01](qwen4-01.md).

## Explanation

Verify rows share the dense trunk and the head. Each row routes its own experts, so a rejected row costs expert traffic, possible misses and possible evictions. Splash loses about 60 tokens/s between its best case and the launch settings. The question covers the number of rows by bytes, rows grouped by expert, the draft running beside the GPU, the acceptance rule under sampling, and whether the model's own prediction block can replace the 790 MB draft. The last point waits for the maintainer. [Record of the place to look](../../modules/apple-m5-pro/qwen4/opportunities.md#3--speculation-that-knows-it-is-a-mixture-of-experts).

## Evidence

- Frame: [speculation](../../modules/apple-m5-pro/qwen4/opportunities.md#3--speculation-that-knows-it-is-a-mixture-of-experts)
- Ticket: [#37](https://github.com/ddonofrio/lwie/issues/37)
- Related: [SPLASH-06](splash-06.md), [SPLASH-04](splash-04.md)
- **Missing.** The draft and verify counters of QWEN4-02.

## History

- 2026-12-23 · Opened with the record written before implementation.
- 2026-12-23 · The maintainer fixed the frame: the baseline is his Splash launch, every setting equals it, fidelity is 98% against Splash. The first design was withdrawn as a restatement of Splash's techniques. The design is split into tasks.

## Next step

The design task writes the full hypothesis records with their predictions and falsifiers.
