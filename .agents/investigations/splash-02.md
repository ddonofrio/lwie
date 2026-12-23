# SPLASH-02 · Read packed Q8_0 weights in prompt products

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen3.5 on Apple M5 Pro, FP16 prefill · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

FP16 prefill expands each Q8_0 tensor into a device buffer per block, about 28 GB of avoidable traffic per block by estimate. Splash decodes into the registers of the matrix product and reports twice the product rate with int8 operands on M5. Variant 02a is exact. Variant 02b rounds activations and enters only for cases whose token IDs and delivered bytes equal the FP16 path. The full experiment record is in the [study note](../../modules/splash/prefill.md).

## Evidence

- Record and plan: [Splash study, prefill.md](../../modules/splash/prefill.md)
- Code: [int8_operands.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/int8_operands.rs), the scalar reference for 02b with unit tests
- Kernels: [prefill_packed.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_packed.metal) for 02a and [prefill_int8.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_int8.metal) for 02b. Routing: `project_packed` in [native_hybrid.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs)
- Checks: [prefill_operands_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_operands_check.rs) holds the synthetic comparison with the scalar references, the product-rate measurement and the comparison on the loaded model
- Issue [#28](https://github.com/ddonofrio/lwie/issues/28)
- **Missing.** Every device measurement. All figures are estimates from code reading and the v0.0.1 report.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.
- 2026-12-23 · Moved to Prototype. Both variants run for the feed-forward projections behind an explicit choice, and the default stays `prefill-fp16`. The recheck of the plan against the code changed four points, listed in the [study note](../../modules/splash/prefill.md#what-the-prototype-changed). Device measurements are pending.
- 2026-12-23 · A review of [pull request 32](https://github.com/ddonofrio/lwie/pull/32) tightened the protocol: an unchanged control arm, eight matched rounds, sampled fixtures and Metal allocation. It also set the consequence of a 02a result that is not bit-equal and raised the scope question below.
- 2026-12-23 · macOS CI compiled the kernel source. Its GPU could not build the pipelines, so the scalar comparison waits for the M5 Pro. The output comparison now covers 1,024 tokens and runs apart from the timing.
- 2026-12-23 · The maintainer asked for a verdict per prompt length and for better approaches before any rejection. The checks now cover prompts from 256 tokens and blocks from 64 positions.
- 2026-12-23 · On the M5 Pro both kernels matched the scalar references in the three layouts, after a fix to the test's own FP16 decoder.

## Next step

Run the steps of the [compute guide](../../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#compare-prompt-operands) in order on the idle M5 Pro. Repeat a winning choice through the SDK.

**02a.** Bit equality is required. If the device shows any different bit, 02a falls under the output rule of 02b.

**Decision rule.** The maintainer settled the scope: whatever improves under [the research rules](../../modules/research.md) is on by default, and whatever wins only at some prompt lengths is selected at those lengths. Int8 changes values by construction, so its equality is claimed for the fixtures tested and no further. Weight staging under 2% of prompt time refutes 02a, and int8 under 1.3× FP16 refutes the present 02b kernels. Before 02b is rejected as an idea, this entry must show which better kernel or operand arrangement was considered and why it would not win either.
