# SPLASH-02 · Read packed Q8_0 weights in prompt products

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen3.5 on Apple M5 Pro, FP16 prefill · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

FP16 prefill expands each Q8_0 tensor into a device buffer per block, about 28 GB of avoidable traffic per block by estimate. Splash decodes into the registers of the matrix product and reports twice the product rate with int8 operands on M5. Variant 02a is exact. Variant 02b rounds activations and enters only for cases whose token IDs and delivered bytes equal the FP16 path. The full experiment record is in the [study note](../../modules/splash/prefill.md).

## Evidence

- Record and plan: [Splash study, prefill.md](../../modules/splash/prefill.md)
- Code: [int8_operands.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/int8_operands.rs), the scalar reference for 02b with unit tests
- Issue [#28](https://github.com/ddonofrio/lwie/issues/28)
- **Missing.** Every device measurement. All figures are estimates from code reading and the v0.0.1 report.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.

## Next step

Run the prompt stage profile and the `matmul2d` product-rate probe on the device. 02a is refuted if weight staging is under 2% of prompt time. 02b is refuted if int8 is under 1.3× FP16.
