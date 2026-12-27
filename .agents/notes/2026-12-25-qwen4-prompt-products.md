# Bring the dense products of a Qwen4 prompt to the rate of the matrix units

Date: 2026-12-25

The products of a prompt with the dense matrices ran at 7.5 million million weights and values a second, where the matrix units of the M5 Pro peak at about 12.5 ([issue #169](https://github.com/ddonofrio/lwie/issues/169)). They now run at 11, as Splash's kernels do, and a prompt takes 10% less time ([report](../../benchmarks/results/qwen4-prompt-products/README.md)).

- **Two forms, and a choice by matrix.** Weights in threadgroup memory win for quantized matrices, and weights in the operands for BF16 and for few outputs. The format and the number of outputs decide, not the names of the matrices.
- **The forms that lost stay as arms only where a program still compares with them.** Weights shared by several SIMD groups lost everywhere, so their code is gone.
- **Outputs stay in FP32.** BF16 would take off 3% of the products at most, and would change what the recurrent state and the attention read.
