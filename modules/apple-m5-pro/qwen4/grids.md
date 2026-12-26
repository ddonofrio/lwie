# Dispatches of a pass and the GPU's cores

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

The Apple M5 Pro has 16 GPU cores. The next stage of a pass waits for the last threadgroup of this one, so a dispatch that ends on few cores leaves the others idle. This page lists the dispatches of a pass and what may shorten those ends. [Issue #161](https://github.com/ddonofrio/lwie/issues/161) asks for it, and [QWEN4-71](../../../.agents/investigations/qwen4-71.md) has the state.

**No other order or split of the dispatches makes a pass faster.** What does is less code in the mixes, from 0.17 ms at 1 row to 0.83 at 16, and the engine uses it.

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

## What a core holds

[A timing](compute/examples/core_groups.rs) runs threadgroups of equal work on the M5 Pro. In microseconds, with 500 steps in every thread:

| Threads of a group | 16 groups | 32 | 64 | 96 | 128 | 256 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 7.8 | 7.7 | 8.7 | 8.2 | 8.2 | 15.2 |
| 128 | 7.6 | 7.9 | 7.9 | 14.7 | 14.8 | 28.4 |
| 256 | 7.6 | 7.9 | 14.8 | 21.6 | 28.4 | 56.0 |
| 512 | 8.0 | 14.8 | 28.4 | 42.1 | 55.7 | 110.5 |
| 1,024 | 14.8 | 28.4 | 55.7 | 83.1 | 110.5 | 219.8 |

A core runs 512 threads at once: one group of 512, two of 256, four of 128 or eight of 64. A group of 1,024 takes twice as long, even alone. This kernel only computes and uses few registers. One that needs more registers or waits for memory can hold fewer.

By this figure the recurrent step, with 32 groups of 256, fills the GPU exactly once.

## The candidates

Every arm ran the same passes on one loaded model, in a rotating and mirrored order, with every expert in memory: 48 to 64 passes a size of each text, at `41289794`. In milliseconds of device time saved, for two code texts:

| Candidate | 1 row | 2 rows | 4 rows | 8 rows | 16 rows |
| --- | --- | --- | --- | --- | --- |
| The usual form again | 0.03, -0.02 | 0.00, 0.01 | 0.07, 0.08 | -0.09, -0.01 | -0.02, -0.04 |
| Small products first | -0.05, 0.04 | -0.01, 0.00 | 0.02, 0.07 | -0.08, -0.09 | 0.03, 0.00 |
| The n-gram sum in 4 threadgroups a row | 0.00, 0.01 | -0.03, 0.02 | -0.02, 0.07 | -0.05, 0.01 | -0.01, -0.03 |
| 16 SIMD groups in the recurrent step | 0.03, 0.01 | 0.04, 0.03 | 0.01, 0.06 | -0.02, -0.07 | 0.06, 0.00 |
| A loop in the second half of a mix in registers | 0.04, 0.00 | 0.01, 0.01 | | | |
| **Mixes in short code** | **0.19, 0.17** | **0.50, 0.50** | **0.55, 0.57** | **0.62, 0.74** | **0.82, 0.83** |

The first five are out: none beats the noise of two equal arms on both texts. So the small product does not leave cores waiting for a time that shows. The code of the order and of the n-gram sum is in the history at `59a25bb5`.

[The mixes](dense-products.md#the-mixes) have the form that won and its splits.
