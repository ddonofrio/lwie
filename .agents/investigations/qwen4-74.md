# QWEN4-74 · How far are the dense products of a prompt from the matrix units' peak?

**Status.** Open · **Stage.** Device test · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #169](https://github.com/ddonofrio/lwie/issues/169). It follows [QWEN4-43](qwen4-43.md).

- **LWIE reads 4,000 tokens in 2.69 s, and Splash in about 1.41** through its server. The device computes for 99.9% of that time.
- **The products of the recurrent and of the attention blocks take 26% of it, and the 80 mixes 14%.** By the design's count of operations the recurrent products are already the fastest stage, at about 14e12 products a second, and the mixes run at 7. [The breakdown](https://github.com/ddonofrio/lwie/issues/54#issuecomment-8062298417) has the times.
- **Nobody has measured the peak** of the matrix units with these shapes.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A product of a chunk decodes 64 inputs for 64 rows in registers, and moves its sums in and out of the matrix units for each set of 16 rows |
| Mechanism | Weights that wait in threadgroup memory leave the registers to one product of 48 rows, which reads its rows from the buffer. The bytes of the next weights come while the units multiply. Competing explanations for a slow product: the decode, the way of the bytes from memory, few outputs for 16 cores, or the change of kernels |
| Prediction | The staged form is faster on every matrix, most where the outputs are few, and comes near a product that decodes nothing |
| Limit of the gain | The same products with weights decoded once (`peak`), and also over the same rows (`peak-one-place`) |
| Control | The kernel of the prompt pass, with 4 sets. Splash's kernel for many rows, from its own library, over the same weights and rows |
| Inputs | The model's weights and random rows |
| Invariants | Forms that differ only in how they divide the work give the same bits. Every form stays within the limit of the products of a pass |
| Falsifier | On every matrix, today's kernel is within 5% of the faster of the peak and Splash's kernel |
| Measurement | GPU time of one command, products one after another, 6 rounds in mirrored orders, each after a command that is not measured. Then the products of nine blocks in the order of a chunk |
| Decision | If the falsifier holds, the products stay as they are. If not, the fastest form of each matrix runs in whole prompts of 4,000 and 32,000 tokens, twice in mirrored order, and stays where they gain |

## Evidence

- [The forms](../../modules/apple-m5-pro/qwen4/compute/src/prompt/staged.metal) and [their test](../../modules/apple-m5-pro/qwen4/compute/tests/prompt_product.rs)
- [The timing program](../../modules/apple-m5-pro/qwen4/compute/examples/dense_time/run/prompt.rs)
- [Commands](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#time-a-change-of-kernel)
- Splash at `4250b866`: `runtime/metal/kernels/shared/gguf_linear.metal:82-130` and `:249-335`, `runtime/ops/KernelSelection.cpp:524-565`

## Results

No run on the device yet. In C++ stand-ins for the kernels, 14 forms equal the scalar products over 1 to 130 rows of eight matrices, and those that only divide the work in another way agree in every bit. A whole prompt of the small made model with two of the staged forms stays within the limits of the other forms.
