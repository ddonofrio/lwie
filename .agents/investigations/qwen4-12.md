# QWEN4-12 · Where a Splash decode cycle spends its time

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, Splash 1.9.1 as launched on Apple M5 Pro, decode · **Opened.** 2026-12-24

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
- **Missing.** Every device measurement.

## History

- 2026-12-24 · Opened from issue #44. Splash's tools read, protocol and reader prepared off the device. The source shows 41 host steps per cycle, one more than the issue states, and that Splash's own step counters overlap GPU work.

## Next step

Run the protocol on the Mac after issue #42.
