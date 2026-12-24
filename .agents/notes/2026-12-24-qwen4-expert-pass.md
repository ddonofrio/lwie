# Prepare the measurement of Qwen4's expert pass

[Issue #52](https://github.com/ddonofrio/lwie/issues/52) asks for the fastest layout of a routed expert. This change adds [four layouts](../../modules/apple-m5-pro/qwen4/compute/src/expert.rs), [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/expert_pass.metal), [the program that checks and times them](../../modules/apple-m5-pro/qwen4/compute/tests/expert_pass_metal.swift) and [the protocol](../../modules/apple-m5-pro/qwen4/expert-pass.md). The investigations are [QWEN4-18](../investigations/qwen4-18.md) to [QWEN4-22](../investigations/qwen4-22.md).

## Decisions

- **Splash is read, not copied.** Its kernels show which choices it made. LWIE's kernels change three of them: they work on the file's own bytes, apply a scale to a sum of 32 products, and compute gate and up in one SIMD group.
- **Equal sizes.** All layouts hold the same bytes, so speed alone decides, together with the conversion on a miss.
- **The layouts share the kernels.** Only the address of a run of 64 inputs changes, so a difference in time belongs to the layout.
- **4-bit weights in the matrix units.** The device multiplies plain 4-bit integers straight from memory, which Splash does not use for its experts. The `nibbles` layout orders the down codes for it.
- **The read alone is measured.** It gives the bound of this Mac in place of the stated bandwidth.

## Validation

`cargo test` covers the layouts against the addresses that the kernels use. The first version of the size table counted Q8_0 blocks as 256 values, and the fixture's own decoder refused it.

No Metal compiler exists on the cloud machine. The kernel source was compiled as C++ with small stand-ins for Metal's types, and its 32 lanes ran as coroutines. Twelve combinations of layout and method matched the scalar decoders for tiles of 1, 2, 3, 6 and 8 rows. The Swift program was type-checked against stand-ins for Metal. On the M5 Pro the matrix kernels first failed to compile, because `decltype` of an operand keeps its address space there. With that type corrected, all 28 kernels matched the scalar decoders over real experts. Nothing is timed yet.
