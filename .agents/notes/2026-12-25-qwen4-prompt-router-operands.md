# Keep the weights of a prompt's router in the matrix units

Date: 2026-12-25

The router of a prompt needs three products for each weight, and wrote every weight into the matrix units again for each 16 rows. It now writes them once for 32 rows. A prompt of 4,000 tokens takes 49 ms less, and one of 65 to 257 tokens about 20 ([report](../../benchmarks/results/qwen4-prompt-products/README.md#router), [QWEN4-77](../investigations/qwen4-77.md)).

- **It is on by default.** It is as exact against f64 sums as the form before, and the fidelity gate passes. Its scores round in another way, so a reply can change where two choices are close.
- **`router_staged` stays off.** It is faster for few rows only, and [issue #184](https://github.com/ddonofrio/lwie/issues/184) adds a choice by the rows of a chunk.
