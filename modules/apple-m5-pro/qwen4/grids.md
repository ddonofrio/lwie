# Dispatches of a pass and the GPU's cores

The Apple M5 Pro has 16 GPU cores. The next stage of a pass waits for the last threadgroup of this one, so a dispatch that ends on few cores leaves the others idle. This page lists the dispatches of a pass and what may shorten those ends. [Issue #161](https://github.com/ddonofrio/lwie/issues/161) asks for it, and [QWEN4-68](../../../.agents/investigations/qwen4-68.md) has the state.

**No time on this page has been measured yet.** The candidates give correct results in the Linux emulator, and all of them are off.

## The dispatches

The engine that joins the open pieces, at `2480f4b1`, ran passes of a small model in the Linux emulator, which wrote down every dispatch. The matrices of the blocks have their real sizes there, so their threadgroups are those of the real model. The number of expert groups follows the chosen experts and is an example. Each entry is threadgroups × threads of a group. A `+` joins products that run side by side, in the order of the commands.

| Dispatch | 1 row | 2 rows | 4 rows | 8 rows |
| --- | --- | --- | --- | --- |
| Mix, first half | 72 × 128 | 76 × 128 | 52 × 256 | 68 × 256 |
| Mix, second half | 64 × 128 | 32 × 256 | 64 × 256 | 64 × 256 |
| Recurrent input products, large + gates | 1,536 × 128 + 8 × 256 | 384 × 512 + 8 × 256 | 384 × 512 + 2 × 512 | 384 × 512 + 2 × 512 |
| The same with rows of FP32 | | 768 × 128 + 8 × 256 | 384 × 128 + 8 × 256 | 384 × 256 + 2 × 1,024 |
| Recurrent step | 32 × 256 | 32 × 256 | 32 × 256 | 32 × 256 |
| Output product | 128 × 256 | 64 × 128 | 16 × 512 | 64 × 128 |
| Attention products: queries, keys and values, index keys | 1,024 × 128 + 2 of 32 × 256 + 16 × 256 | 128 × 256 + 2 of 32 × 256 + 16 × 256 | 256 × 256 + 2 of 16 × 512 + 4 × 1,024 | 256 × 128 + 2 of 16 × 512 + 4 × 1,024 |
| Attention store | 21 × 32 | 42 × 32 | 84 × 32 | 168 × 32 |
| Attention, 40 tokens of context | 16 × 1,024 | 32 × 1,024 | 32 × 1,024 | 8 × 256 |
| Expert route | 64 × 128 | 64 × 128 | 64 × 128 | 64 × 128 |
| Experts, all in memory | 432 × 64 | 624 to 672 × 64 | 768 to 1,056 × 64 | 960 to 1,200 × 64 |
| N-gram products | 512 + 128 × 128 | 512 + 128 × 128 | 512 + 128 × 128 | 512 + 128 × 128 |
| N-gram gate and sum | 1 × 256 each | 2 × 256 each | 4 × 256 each | 8 × 256 each |
| Embedding, n-gram decoding | 1 × 64 each | 2 × 64 each | 4 × 64 each | 8 × 64 each |
| Head | 64 × 256 | 64 × 256 | 128 × 128 | 128 × 128 |
| Best tokens | 1 × 256 | 2 × 256 | 4 × 256 | 8 × 256 |

Two kinds of dispatch end on few cores:

- **A small product behind a large one.** The products of a mixer run side by side, and the smallest comes last. At 4 and 8 rows the gates are 2 threadgroups behind 384. They start when almost all of the others have, so up to 14 cores can wait for them.
- **Fewer threadgroups than cores.** The n-gram gate and sum, the embedding, the decoding and the best tokens have one threadgroup for each row. They run once in a pass, against 160 halves of mixes.

The recurrent step and the attention at a short context take one or two threadgroups a core. Whether that fills a core depends on how many it holds at once, which [a timing](compute/examples/core_groups.rs) measures. Splash plans its attention for 2 threadgroups a core, and for 3 when it reads chosen blocks (`runtime/ops/KernelCalibration.hpp` 848 and 857 at `4250b866`).

## Candidates

| Candidate | Change | Bits |
| --- | --- | --- |
| Small products first | `Grids::small_first`: products side by side start with the one of fewest outputs | The same |
| The n-gram sum in parts | `Grids::parted_add`: 4 threadgroups for each row | The same |
| Wider recurrent step | 16 SIMD groups in a threadgroup in place of 8, so 16 threadgroups in place of 32. It lost alone with [an older kernel](../../../.agents/investigations/qwen4-33.md). Other GPUs can refuse threadgroups of 512 threads and keep 8 | The same in the emulator. The device can round the last bits otherwise |
| Mixes in short code | `Half::slim`: 32 inputs at a time, with the parts in turns, and low-rank rows of BF16 that the matrix units read themselves. The usual kernels use the matrix units from 3 rows on. One arm also uses them at 1 and 2. Another keeps the registers there and loops over the runs of the second half | Other rounding, within the bounds of the tests |

The last one changes no grid. It copies what won in [the dense products](dense-products.md#rows-in-bf16), and it is here because the same run times it. Less code has a second reason: with the commands of a pass sorted by kernel, [issue #160](https://github.com/ddonofrio/lwie/issues/160) measured 0.9 ms less at 1 row and 1.1 ms less at 4 and 8, so a change of kernel has a cost. The mixes are 162 dispatches of a pass.

[The program](compute/DEVELOPMENT.md#time-the-verify-pass) `verify_pass grids` runs every pass with each candidate alone and with all of them together.
