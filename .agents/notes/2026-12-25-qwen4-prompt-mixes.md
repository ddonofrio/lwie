# Join the steps of a mix with its products in a Qwen4 prompt

Date: 2026-12-25

The mixes took 381 ms of a prompt of 4,000 tokens ([issue #175](https://github.com/ddonofrio/lwie/issues/175)). They now take 243, and whole prompts 3% less than with the products in registers ([report](../../benchmarks/results/qwen4-prompt/README.md#the-mixes-over-staged-weights)).

- **One kernel for the dense products and for both halves of a mix.** `staged.metal` with `MIX` does the small step on the sums that wait in threadgroup memory. A faster loop for the dense products then reaches the mixes too.
- **`Options::mixes` has one size for both halves.** The other sizes, slices, a norm without barriers and BF16 streams in the gates won nothing, so their code is gone. `5d11f61b` holds it, and [QWEN4-78](../investigations/qwen4-78.md) the times.
- **The second mix of a block still gates the streams in FP32.** The router reads those rows, and BF16 gave no time back.
