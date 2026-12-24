# Write faster forms of the Qwen4 draft's attention and products

[Issue #149](https://github.com/ddonofrio/lwie/issues/149) takes the draft's run without its head, about 1.27 of 1.975 ms in every cycle. The parts took 1.48 to 1.57 ms alone in the first form of the kernels, and their bytes need about 0.57 ms at 307 GB/s.

The [kernels](../../modules/apple-m5-pro/qwen4/compute/src/draft/kernels.metal) now have three more forms, all off: the attention to the window in the matrix units, eight SIMD groups for 32 outputs of a product, and one BF16 number for each value of a row. The [note on the draft](../../modules/apple-m5-pro/qwen4/draft.md#forms-still-to-be-timed) explains them.

## Decisions

- The block's keys and values lie in the window's own ring, over the oldest slots. A part of their own would need another product and another mask. The cost is the oldest seven of 2,048 tokens once the window is full.
- The sums of a product add their two halves in the registers in every form. The bits are the same, and eight SIMD groups fit in the memory of a threadgroup.
- `remainder: false` now is a product of 8 rows. Before, it was one of 16 with zeros, which could save nothing.
- The defaults stay those of [the first note](2026-12-24-qwen4-draft.md) until the device says otherwise.

## Validation and open work

The device tests pass in the emulation of the GPU on Linux: the default equals the scalar form past the end of the window, eight SIMD groups give its guesses, and the matrix units and the single numbers stay near it. The emulation says nothing about speed. [QWEN4-65](../investigations/qwen4-65.md) has the plan for the Mac mini.
