# QWEN4-73 · Can a mixer's kernel run inside the product that feeds it?

**Status.** Open · **Stage.** Prototype · **Scope.** Recurrent blocks, attention blocks and the n-gram stage of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, 1 to 8 rows · **Opened.** 2026-12-25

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

- [The mode](../../modules/apple-m5-pro/qwen4/compute/examples/dense_time/run/heads.rs) and [the test of equal bits](../../modules/apple-m5-pro/qwen4/compute/tests/dense_product.rs), which passes in the emulation of the GPU on Linux
- **Missing.** Every run of `heads`.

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

## History

- 2026-12-25 · Opened before any run of `heads`. The n-gram half closed with the times of issue #116.
- 2026-12-25 · The attention's thread showed that the attention inside its query projection saves no wait, because the keys and values still go through a store of their own. The store inside the products saves one. So the test times 256 outputs a group for queries, keys and values together.
- 2026-12-25 · The test moved to main, where the short kernels of issue #120 read rows in BF16 from two rows on. They are the control now, and their grid for the recurrent blocks has 384 threadgroups from two rows on. The arms take turns with them too. A group whose last turn would read past the matrix is refused.

## Next step

Run `dense_time heads` on the Mac mini.
