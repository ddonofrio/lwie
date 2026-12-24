# QWEN4-58 · Bring the chained expert pass closer to the bandwidth

**Status.** Open · **Stage.** Implementation · **Scope.** Routed and shared experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, 1 to 8 rows · **Opened.** 2026-12-24

## Reason

[Issue #130](https://github.com/ddonofrio/lwie/issues/130) asks why each further row costs LWIE more than Splash. The expert products are one part: they reach about 80% of the stated bandwidth, and from three rows they stay 0.1 to 0.4 ms behind Splash's chained kernel over the same bytes, for a cause that [QWEN4-26](qwen4-26.md) left open.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 8 rows with the shared expert the pass takes 8.07 to 8.20 ms, Splash's about 7.7, and only reading the routed experts 6.84. Decoding the scales of down once took 0.3 ms off |
| Mechanism | A lane spends arithmetic, loads and threadgroup memory that Splash's kernel does not. Each part is small, and a core that waits for its lanes reads less |
| Competing explanation | The gap lies in how the threadgroups meet at the end of a block, and no change inside a threadgroup moves it. The arms without waits between blocks tell the two apart |
| Prediction | At 8 rows `same` takes at least 0.1 ms less than the chosen form, and `every` is within the noise of Splash's kernel or ahead. At one and two rows only `ahead` and `shared-tiles` can change anything, by less than 0.1 ms |
| Control | The chosen form, `tiles-walk-chained-once-split2` with the shared expert first, and Splash's kernel twice in a round |
| Inputs | 1, 2, 3, 4, 5, 6 and 8 rows, as in QWEN4-26, two runs of 12 rounds |
| Invariants | The outputs stay within the limits of the protocol, and the forms marked so keep every bit |
| Falsifier | No form takes less time than the chosen one by five times the noise at any number of rows |
| Measurement | The [protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md#what-may-close-the-gap), then the step of the engine with the winners |
| Decision | A form goes in at the row counts where it wins and harms no other. A form that changes a bit also has to pass the fidelity gate |

## Evidence

- [Kernel](../../modules/apple-m5-pro/qwen4/compute/src/expert_pass.metal), [device program](../../modules/apple-m5-pro/qwen4/compute/tests/expert_pass_metal.swift), mode `compare` with `--only forms`
- [Test of the bits](../../modules/apple-m5-pro/qwen4/compute/tests/expert_forms.rs), which so far passed only in the CPU emulation
- Missing: every time on the device

## History

- 2026-12-24 · Opened with the kernels, before any run on the device.

## Next step

Run the two comparisons on the Mac, then time the engine's step with the winners at 1, 2, 4 and 8 rows. Reopen after a decision only for a change that is not in the table of forms.
