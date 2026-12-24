# QWEN4-12 · Where a Splash decode cycle spends its time

**Status.** Confirmed · **Stage.** Measured · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, Splash 1.9.1 as launched on Apple M5 Pro, decode of code prompts. Prose and the waiting of 8 rows on a short prompt stay open · **Opened.** 2026-12-24

## Reason

Issue [#44](https://github.com/ddonofrio/lwie/issues/44), part of [#41](https://github.com/ddonofrio/lwie/issues/41). An uncontrolled record gives 24.4 ms per cycle and 2.6 tokens per cycle, and nothing says how that time divides. LWIE can only win where Splash spends time that the chip does not require.

## Explanation

The question is the split of a cycle between kernels, dispatch boundaries, verify rows and host steps. The [profile note](../../modules/apple-m5-pro/qwen4/splash-profile.md) holds the measurements, the rules fixed before the run and the commands.

| Field | Record |
| --- | --- |
| Observation | Launch of 2026-12-22: 898 cycles, 21.85 s of decode, 9.3 s of host steps, 98.3% of routed experts resident (issue #41) |
| Mechanism | Splash cuts a cycle at 41 host steps. The passes over resident experts run beside each step, so part of the 9.3 s hides GPU work. The rest leaves the GPU without work |
| Competing explanation | The host steps overlap almost completely, and the time is in the kernels |
| Prediction | None signed. This is a measurement of another engine. The share of the cycle without GPU work decides between the two explanations |
| Control | Splash `4250b866`, a separate copy with a buffer trace in its instrumented backend, the launch's store sizes |
| Falsifier | Waiting below five times the noise of two equal runs refutes the first explanation |
| Decision | Feeds [#50](https://github.com/ddonofrio/lwie/issues/50), [#52](https://github.com/ddonofrio/lwie/issues/52), [#53](https://github.com/ddonofrio/lwie/issues/53) and [#54](https://github.com/ddonofrio/lwie/issues/54) |

## Evidence

- [Protocol](../../modules/apple-m5-pro/qwen4/splash-profile.md) and its [reader](../../scripts/splash_profile.py), covered by [synthetic logs](../../scripts/test_splash_profile.py)
- [Results](../../modules/apple-m5-pro/qwen4/splash-profile.md#results) of 57 runs. The raw logs stay on the Mac in `~/lwie-splash-profile/out`
- **Missing.** The waiting of 8 rows on a short prompt, measured by both instruments in one run. They give 1.3 to 3.2 ms from different runs.

## History

- 2026-12-24 · Opened from issue #44. Splash's tools read, protocol and reader prepared off the device. The source shows 41 host steps per cycle, one more than the issue states, and that Splash's own step counters overlap GPU work.
- 2026-12-24 · Confirmed for code prompts only, with a smaller effect than the counters suggest. The GPU is without work for a median of 2.27 and 4.34 ms per cycle on the two code prompts, above the 1.2 ms of noise. Prose stays open: 1.08 and 1.59 ms, one on each side of the limit. The waiting of 8 rows on a short prompt stays open too, because the two instruments differ by more than the 1 ms fixed before the run. Between 55% and 80% of the launch's host-step time overlaps GPU work. The expert passes are the largest cost.

## Next step

Use the results in [#52](https://github.com/ddonofrio/lwie/issues/52), [#53](https://github.com/ddonofrio/lwie/issues/53), [#54](https://github.com/ddonofrio/lwie/issues/54) and [#50](https://github.com/ddonofrio/lwie/issues/50). Reopen if Splash's version or the launch's store changes.
