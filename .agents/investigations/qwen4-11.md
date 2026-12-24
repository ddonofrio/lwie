# QWEN4-11 · A fidelity reference from Splash

**Status.** Confirmed · **Stage.** Device test · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, Splash 1.9.1 on Apple M5 Pro · **Opened.** 2026-12-24

## Reason

Issue [#43](https://github.com/ddonofrio/lwie/issues/43), part of [#41](https://github.com/ddonofrio/lwie/issues/41). LWIE has to agree with Splash at 98%. Splash's server returns no probabilities, and its replies are not repeatable in this launch, so replies cannot serve as the reference.

## Explanation

Splash's `teacher-logits` writes the logits of its production runtime for a fixed text. The question is whether those logits form a stable reference, and how much of the 2% that LWIE may differ Splash already uses against itself.

| Field | Record |
| --- | --- |
| Observation | Splash says that seeded and greedy outputs can differ from run to run (`runtime/engine/RuntimeResources.mm:435` at `4250b866`) |
| Mechanism | That variation comes from the number of rows a decode cycle verifies. The tool verifies eight rows in every cycle, so it removes that cause. Prompt and decode paths still add products in another order |
| Prediction | A repeated run agrees on at least 99.5% of the first choices. A run with other windows agrees less than the repeat |
| Inputs | The four recorded greedy replies of [#42](https://github.com/ddonofrio/lwie/issues/42), two code and two prose, at least 4,096 positions |
| Invariants | The launch's runtime options, GGUF and draft. Every reply position is scored once |
| Falsifier | A repeat below 99.5% |
| Decision | The [fidelity protocol](../../benchmarks/qwen4-fidelity.md) fixes the counting rule |

Both predictions held. A repeated run is identical in every bit, so the reference is stable. A run with other windows agrees with it on 96.4% of the first choices. That difference exceeds the 2% that a plain 98% leaves, so the mark became relative to it. The [report](../../benchmarks/results/qwen4-splash-baseline/reference.md) holds the figures.

## Evidence

- [Protocol](../../benchmarks/qwen4-fidelity.md), [tool](../../benchmarks/fidelity.py) and its [tests](../../benchmarks/tests/test_fidelity.py) with a synthetic stand-in for Splash's tool
- The [answer on how the 98% is counted](https://github.com/ddonofrio/lwie/issues/43#issuecomment-8028168400) and how it was read
- On 256 synthetic rows of the real vocabulary size, the first choices and the KL divergence equal those of Splash's own `logit_compare.py`
- [Reference report](../../benchmarks/results/qwen4-splash-baseline/reference.md), with the token sequences, the digests and the comparisons of Splash with itself
- Raw data: `.build/qwen4-fidelity-evidence` on the measuring machine
- **Missing.** Why Splash's two routes differ. BF16 K/V leaves the difference as large, so int8 K/V is not the main cause.

## History

- 2026-12-24 · Opened from issue #43. The tool and protocol were written without the Mac.
- 2026-12-24 · Confirmed. The capture ran on the Mac. Runs with the whole reply decoded and with BF16 K/V were added after the comparison of window sizes showed the difference.
- 2026-12-24 · The maintainer approved the relative pass mark.

## Next step

None here. The FP32 model of [#48](https://github.com/ddonofrio/lwie/issues/48) is compared with both routes, which shows the one closer to exact arithmetic. Reopen if the launch changes its Splash version, GGUF or K/V format.
