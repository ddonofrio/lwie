# QWEN4-73 · Can a mixer's kernel run inside the product that feeds it?

**Status.** Open for one row of the recurrent blocks, closed for the rest · **Stage.** Prototype · **Scope.** Recurrent blocks, attention blocks and the n-gram stage of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, 1 to 8 rows · **Opened.** 2026-12-25

## Reason

[Issue #162](https://github.com/ddonofrio/lwie/issues/162). The waits of a pass cost 2.7 ms at one row and 3.9 at four. Work that starts beside the dispatch before it and looks for its rows lost time in every form but one (QWEN4-50). Where a threadgroup reads only what it has computed itself, one dispatch can do both kernels, and nobody has to look.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The wait between the products of a recurrent block and its step costs 0.17 to 0.20 ms a pass at one row and 0.26 to 0.44 at four (issue #54) |
| Mechanism | A threadgroup that computes every output of a head can go on with the head's own work behind a barrier of its own. The other threadgroups then do not have to end first |
| Prediction | A grid by whole heads costs the products less than that wait |
| Limit of the gain | The wait itself |
| Control | The engine's own choices for each product, with a repeated arm |
| Inputs | The real weights and rows of made numbers |
| Invariants | A threadgroup takes its outputs in turns, so the parts and with them every sum stay as they are. The device test asks for equal bits |
| Falsifier | In the order of a pass, the grid by heads costs more than the wait that a joined kernel saves: 0.2 ms at one row or 0.4 at four for the recurrent blocks, 0.1 for the attention |
| Measurement | `dense_time heads`, no joined kernel yet |
| Arms | 768 outputs a group for the recurrent blocks, 512 with the keys computed twice, 256 for the attention's queries, keys and values. For each, every split over 4 to 32 SIMD groups, with the engine's parts and with others |
| Decision | A half whose falsifier holds closes. The other gets its joined kernel, which stays where the whole pass is faster and no bit changes |

## What a head reads

Counted in [the recurrent kernel](../../modules/apple-m5-pro/qwen4/compute/src/recurrent.metal). The product gives 2,048 values of queries, 2,048 of keys, 4,096 of values and 4,096 of gates. Two value heads share one of 16 key heads.

- **A key head with both value heads** needs 768 outputs, so the grid has 16 threadgroups.
- **A value head alone** needs 512, and its query and key come out twice in a pass. That is 32 threadgroups and a third more bytes.
- **The decays** come from a second product, `ssm_beta_alpha`, of another format. A joined kernel has to compute its head's four outputs too, or wait for them. The issue does not name it.
- **The rows before** in the tree come out of the same threadgroup, so a tree needs nothing from another one.

## Evidence

- [The mode](https://github.com/ddonofrio/lwie/blob/958f0dca4cef89281440fcc6c751a627f13b4e08/modules/apple-m5-pro/qwen4/compute/examples/dense_time/run/heads.rs) and [the test of equal bits](https://github.com/ddonofrio/lwie/blob/958f0dca4cef89281440fcc6c751a627f13b4e08/modules/apple-m5-pro/qwen4/compute/tests/dense_product.rs), which passes in the emulation of the GPU on Linux and on the M5 Pro (11 tests). Both are at `958f0dca` and not in main

**The n-gram stage: closed.** Issue #116 had already built its gate and its sum as one dispatch, with one threadgroup for each row. Measured on the M5 Pro at `010bfbe8`, whole passes, every expert in memory. Milliseconds of the device saved, the median:

| Rows | Pass | One dispatch | Repeated arm |
| ---: | ---: | ---: | ---: |
| 1 | 12.38 | -0.025 | -0.009 |
| 2 | 14.66 | +0.010 | +0.072 |
| 4 | 18.4 | -0.007 | -0.014 |
| 4, repeated | 18.4 | -0.028 | -0.040 |
| 4, prose | 18.4 | -0.008 | +0.025 |
| 8 | 22.47 | +0.005 | +0.001 |

It is level at every size. The stage runs once in a pass, so the join can save one wait and not 30.

**The grids by heads, on the M5 Pro on 2026-12-29.** `dense_time heads` at `958f0dca` in one process of 65 s on the [steady testbed](../../benchmarks/steady.md): fan at its maximum, High Power, verdict accepted, mean GPU clock 1,620 of 1,620 MHz, at most 67.1 °C. All dense products of a pass in its order, each waiting as in the engine. Milliseconds against the engine's grids, the median and the range by rounds:

| Rows | Products of a pass | Repeated arm | Recurrent blocks | Attention | Both |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.153 | +0.003 (-0.080 to +0.116) | -0.036 (-0.141 to +0.043) | +0.274 (+0.171 to +0.551) | +0.230 |
| 2 | 8.455 | -0.004 (-0.147 to +0.085) | +0.247 (+0.110 to +0.336) | +0.046 (-0.048 to +0.145) | +0.283 |
| 4 | 8.824 | +0.010 (-0.089 to +0.103) | +0.216 (+0.128 to +0.263) | +0.055 (-0.036 to +0.137) | +0.265 |

The pass takes the fastest grid of each shape. For the recurrent blocks that grid splits the inputs in other parts than the engine, so its sums round otherwise. The 30 products alone show both kinds:

| Rows | Engine | Best with the engine's bits | Best with other bits | Keys computed twice, best |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.856 | +0.035 | +0.028 | +0.404 |
| 2 | 1.881 | +0.487 | +0.237 | +1.207 |
| 4 | 1.899 | +0.494 | +0.238 | +1.220 |

**Against the falsifier.**

- **Recurrent blocks, one row: stands.** The grid costs 0.035 ms with equal bits, and the wait is 0.17 to 0.20. At most 0.13 to 0.17 ms are left, about 1% of a pass of 12.4 ms. This is arithmetic on two measurements and not a measured gain.
- **Recurrent blocks, 2 and 4 rows: refuted.** With the engine's bits the grid costs 0.49 ms, more than the 0.26 to 0.44 of the wait at four rows. The grid with other bits stays under the 0.4 of the rule, but a joined kernel may change no bit. The wait at two rows was not measured apart. It would have to be longer than the one at four.
- **Attention, one row: refuted.** 0.27 ms against 0.1. Each of its products alone is level, and the cost appears when the queries, keys and values run together. The cause is not known.
- **Attention, 2 and 4 rows: not refuted, and not built.** About 0.05 ms are left of the 0.1, 0.3% of a pass. The repeated arm moves by up to 0.15 ms, so this timer could not show the gain.
- **A group for each value head: refuted** at every size.

## History

- 2026-12-25 · Opened before any run of `heads`. The n-gram half closed with the times of issue #116.
- 2026-12-25 · The attention's thread showed that the attention inside its query projection saves no wait, because the keys and values still go through a store of their own. The store inside the products saves one. So the test times 256 outputs a group for queries, keys and values together.
- 2026-12-25 · The test moved to main, where the short kernels of issue #120 read rows in BF16 from two rows on. They are the control now, and their grid for the recurrent blocks has 384 threadgroups from two rows on. The arms take turns with them too. A group whose last turn would read past the matrix is refused.
- 2026-12-29 · First run of `heads`. It closes the recurrent blocks at 2 and 4 rows. The attention closes too, refuted at one row and with too little left at 2 and 4. One row of the recurrent blocks is left.

## Next step

Count the passes of one row in served replies. A joined kernel for them can save about 1% of those passes alone, and it also has to compute the head's decays from `ssm_beta_alpha`. Write it only if these passes are a large part of the time of a reply. Otherwise close the entry.
