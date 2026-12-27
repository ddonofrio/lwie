# QWEN4-67 · Bring the chained expert pass closer to the bandwidth

**Status.** Confirmed · **Stage.** Integration · **Scope.** Routed and shared experts of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, 1 to 8 rows · **Opened.** 2026-12-24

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
- [Test of the bits](../../modules/apple-m5-pro/qwen4/compute/tests/expert_forms.rs), which passes on the device
- [Times alone and in whole passes](../../benchmarks/results/qwen4-expert-forms/README.md)

## History

- 2026-12-24 · Opened with the kernels, before any run on the device.

- 2026-12-25 · Two runs alone, one form at a time. `narrow` wins at every size and `wide` from 3 rows on. `ahead` and `lean` lose from 3 rows on when alone, and `turns2` everywhere. All six together beat Splash's kernel at every size, though the prediction only reached its noise. `wide` keeps every bit on the device, against what the table of forms said.
- 2026-12-25 · Kernels cost more in the engine, where others run in between, so whole passes decide. Every form ran on the same pass, on three texts. There `ahead` wins at every size once `narrow`, `wide` and `rounded` are on, and `lean` still loses. The four together save 0.20, 0.25, 0.54 and 0.71 ms at 1, 2, 4 and 8 rows, while the repeated arm moves by 0.03 at most. Why `ahead` helps there from 3 rows on and not alone is not known.
- 2026-12-25 · `narrow`, `wide` and `ahead` are on. `lean` and `turns2` are out of the kernel. `rounded` changes bits and stays off until its fidelity run.
- 2026-12-25 · On the tree that joins the later pieces, the four forms save 0.21, 0.27, 0.52, 0.53 and 0.62 ms at 1, 2, 3, 4 and 8 rows. `rounded` passes the fidelity gate at 1, 2, 4 and 8 rows and wins over the other three on all three texts at each size, so it is on. `tiled_shared` wins at 2 and 4 rows and loses at one, also against a copy in the file's order, so the order is the cause and not the copy.
- 2026-12-25 · Two more kernels take the shared expert in tiles without the early load of `ahead` for it. At one row all three lose on all three texts, by 0.03 to 0.11 ms. At 2 rows they gain 0.07 to 0.11, at 4 up to 0.09, at 8 nothing. No size can have its own order without a second copy of 134 MB. `tiled_shared` left the kernel.

## Next step

None. The form of this entry is the default of the engine.
