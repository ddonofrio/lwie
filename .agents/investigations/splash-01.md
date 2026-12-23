# SPLASH-01 · Decide which Splash techniques to adopt

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen3.5 on Apple M5 Pro and a future Qwen4-35B-A3B module · **Opened.** 2026-12-23

## Reason

Issue [#21](https://github.com/ddonofrio/lwie/issues/21) asks for a study of [Splash](https://github.com/incoai/splash) 1.9.1 and a decision per technique.

## Explanation

The issue lists five candidates: GPU-ordered weights across the whole model, unpacking weights inside the GPU during prefill, an 8-bit K/V cache, multi-token prediction in the service, and experts split between RAM and SSD for Qwen4.

What this journal already holds for each:

- **Weight layout.** No investigation of a GPU-ordered layout for the attention or recurrent projections is recorded in the repository. The closest work is the tiled feed-forward down projection and split Q8_0 planes of [DECODE-01](decode-01.md) and [VOCAB-01](vocab-01.md), and the interleaved prefill pack of [PREFILL-03](prefill-03.md), which has a row-major control switch.
- **Prefill unpacking.** [PREFILL-03](prefill-03.md) stages FP16 operands in a device buffer. Its register variant is in [PREFILL-04](prefill-04.md).
- **K/V precision.** [KV-01](kv-01.md) covers FP32 to FP16. Nothing covers 8 bits.
- **MTP.** [MTP-01](mtp-01.md) and [MTP-02](mtp-02.md).
- **Experts.** Nothing. LWIE has no mixture-of-experts support.

## Evidence

- Issue [#21](https://github.com/ddonofrio/lwie/issues/21)
- Study: [modules/splash](../../modules/splash/README.md), with a verdict, an experiment record and a plan per candidate
- **Missing.** Any measurement. The issue states that none of the techniques was measured in isolation. The study ran without the model or the device.

## History

- 2026-12-23 · Opened from issue #21.
- 2026-12-23 · Analysis complete. Verdicts: adopt [SPLASH-04](splash-04.md) first and [SPLASH-02](splash-02.md) as an experiment. Postpone [SPLASH-03](splash-03.md), [SPLASH-05](splash-05.md), [SPLASH-06](splash-06.md) and [SPLASH-07](splash-07.md). The study also raised prompt-prefix reuse, issue [#30](https://github.com/ddonofrio/lwie/issues/30).

## Next step

Each candidate continues in its own entry. This entry closes when the device measurements of issue [#29](https://github.com/ddonofrio/lwie/issues/29) settle the postponed candidates.
