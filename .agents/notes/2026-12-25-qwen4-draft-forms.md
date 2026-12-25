# Shorten the Qwen4 draft's attention and products

[Issue #149](https://github.com/ddonofrio/lwie/issues/149) takes the draft's run without its head, about 1.27 of 1.975 ms in every cycle. The parts took 1.48 to 1.57 ms alone in the first form of the kernels, and their bytes need about 0.57 ms at 307 GB/s.

The [kernels](../../modules/apple-m5-pro/qwen4/compute/src/draft/kernels.metal) now attend to the window in the matrix units, in BF16, and divide the products among more SIMD groups and threadgroups. A run takes 1.53 ms on the Mac mini. A form with one BF16 number for each value of a row is in the code and off. The [note on the draft](../../modules/apple-m5-pro/qwen4/draft.md#how-the-kernels-save-time) explains them.

## Decisions

- The block's keys and values lie in the window's own ring, over the oldest slots. A part of their own would need another product and another mask. The cost is the oldest seven of 2,048 tokens once the window is full.
- The sums of a product add their two halves in the registers in every form. The bits of that step are the same, and eight SIMD groups fit in the memory of a threadgroup.
- `remainder: false` now is a product of 8 rows. Before, it was one of 16 with zeros, which could save nothing.
- The guesses change in 2.6% of the rows against the scalar form, and the tokens a pass do not. A guess decides nothing about the text, because the target tests it. The exact window stays as the control, with its check against the scalar form.

## Validation and open work

The device tests pass on the Mac mini. [QWEN4-65](../investigations/qwen4-65.md) has the times of every form and the tokens a pass. The run inside a cycle of the engine is still to be measured.
