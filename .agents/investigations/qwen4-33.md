# QWEN4-33 · Read and write the recurrent state once for all the rows of a tree

**Status.** Open · **Stage.** Prototype · **Scope.** Recurrent blocks of Qwen4-35B-A3B on Apple M5 Pro, isolated kernel, 1 to 16 rows · **Opened.** 2026-12-24

## Reason

[Issue #81](https://github.com/ddonofrio/lwie/issues/81), from the design in [#54](https://github.com/ddonofrio/lwie/issues/54). A pass checks up to 16 rows of a tree, and only the kept rows may change the 62.9 MB of recurrent state.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash applies the kept rows in the next step too, so its step reads and writes the state once (`runtime/metal/kernels/common/gdn_decode.h` 34-41 at `4250b866`). It walks chains of up to four rows, and gives the rows of longer chains and of trees from transformed queries, whose bits differ from plain steps (`gdn_decode.h`, `kGdnDirectRead`). Its recurrent dispatches take 0.60 ms plain and 0.68 ms at 8 rows, each alone ([PR #72](https://github.com/ddonofrio/lwie/pull/72)) |
| Mechanism | A thread holds its part of a state row in registers, walks the tree and comes back to a saved part after a branch. Memory moves 126 MB a pass for any number of rows |
| Competing explanation | The saved parts and the operands of 16 rows take so many registers and so much group memory that fewer groups share a core, and the walk loses what it saves in traffic |
| Prediction | The time is close to that of a kernel that only reads and writes the state. Each more row costs 10 to 30 µs over the 30 blocks. A copy of the state for each row adds up to 126 MB of traffic a row, about 0.4 ms at 307 GB/s |
| Control | The same kernel with a state for each row in memory, and a kernel that only reads and writes the states |
| Inputs | Synthetic rows and weights of the real sizes. The time does not depend on the values. A read of 256 MB before each command empties the caches |
| Invariants | One row equals the reference within 1e-5. Rows of chains and trees, and the state after them, equal plain steps bit for bit |
| Falsifier | The walk is slower than the copies at some row count, or a bit differs |
| Measurement | GPU time of one command of 30 dependent dispatches at 1, 2, 4, 8 and 16 rows, chains and trees, mirrored orders |
| Decision | The faster arm stays, by row count if they cross. The copies are the fallback if the walk is not exact |

The arms with 4 and 16 SIMD groups in a group test how the 128 rows of a head's state are best divided. Two value heads share a key head, and each of their groups computes the normed query and key. One group for both would save that and leave 16 groups for 20 cores. If the time grows with the rows by more than predicted, measure this first.

## Evidence

- [The note](../../modules/apple-m5-pro/qwen4/recurrent-step.md), [the plan of a pass](../../modules/apple-m5-pro/qwen4/compute/src/recurrent.rs), [the kernel](../../modules/apple-m5-pro/qwen4/compute/src/recurrent.metal) and [the tests](../../modules/apple-m5-pro/qwen4/compute/tests/recurrent.rs)
- [The timing](../../modules/apple-m5-pro/qwen4/compute/examples/recurrent_step/timing.rs)
- **Missing.** Every measurement on the Mac mini, and the check on the real file.

## History

- 2026-12-24 · Opened from issue #81 with the emulation in scalar code, which passes the three checks.

## Next step

Run the tests, the stage check and the timing on the Mac mini.
