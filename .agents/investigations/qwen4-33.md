# QWEN4-33 · Read and write the recurrent state once for all the rows of a tree

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Recurrent blocks of Qwen4-35B-A3B on Apple M5 Pro, isolated kernel, 1 to 16 rows · **Opened.** 2026-12-24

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
- Mac mini, M5 Pro, macOS 27.2.1, swap flat, at `9ce40bf` and `f0b0646`. Raw output in `~/lwie-recurrent-results`. State and tape take 118,210,560 bytes.

GPU milliseconds of 30 dependent dispatches, medians of 100 rounds, each arm storing the state in every pass. A second run differs by at most 0.005 from the figures of every arm but the copies. Splash's own dispatches took 0.60 ms at one row and 0.68 at 8, each alone, so they are no paired control.

| Rows | Walk | Copies | Read | Wide | Read, wide | Walk, 4 groups | Walk, 16 groups | Inputs only |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.534 | 0.678 | 0.531 | 0.536 | 0.533 | 0.535 | 0.561 | 0.120 |
| 2 | 0.601 | 0.879 | 0.583 | 0.615 | 0.593 | 0.617 | 0.642 | 0.120 |
| 4 | 0.682 | 1.291 | 0.617 | 0.715 | 0.667 | 0.712 | 0.729 | 0.122 |
| 8 | 0.871 | 2.143 | 0.743 | 0.936 | 0.890 | 1.020 | 0.949 | 0.140 |
| 8, tree | 0.984 | 1.976 | 0.731 | 0.971 | 0.880 | 1.211 | 1.105 | 0.143 |
| 16 | 1.238 | 3.950 | 1.044 | 1.376 | 1.526 | 1.546 | 1.388 | 0.186 |
| 16, tree | 1.796 | 3.859 | 1.007 | 1.770 | 1.490 | 2.613 | 1.921 | 0.185 |

- *Read* gives the outputs from the state before the pass. Each query first goes back over the rows before it, as in Splash's `gdn_decode_transform`. It wins from 2 rows on and ties at one.
- *Wide* spreads a state row over the 32 lanes of a SIMD group instead of four.
- *Inputs only* leaves the state out. Two value heads share a key head and each computes its normed rows, so sharing them could save at most half of this column.

The bits on the real model, 29 tokens, all 30 blocks: the state after passes of trees equals the state of plain steps in every bit, in every form. The outputs of the walk do too. The outputs of *read* differ from plain steps by up to 1.1e-5 of the row's root mean square. A pass of 8 rows already differs from one of a single row by more in the dense products, which round their rows to BF16.

**The first kernel's errors**, explained by the fifth turn below. One row against the reference: the root mean square of the error is 1.5e-7 to 4.2e-7, but single values pass 1e-5 in 13 of the 30 blocks, up to 5.4e-5 in block 17. Against rows computed in f64 from the same products, the reference itself misses by up to 1.0e-5 there. All forms of the kernel miss by about the same, so the error comes from what they share: the inputs or the norm.

- `recurrent-late`, which reads the products of the row before, fails in all 30 blocks, as it has to.

## History

- 2026-12-24 · Opened from issue #81 with the emulation in scalar code, which passes the three checks.
- 2026-12-24 · Two turns on the Mac mini. *Read* is the only form from here on. The code of the others is in `f0b0646`. The coordinator of the project accepts outputs that equal plain steps within rounding, on condition that the state stays equal in every bit.
- 2026-12-24 · Third turn, at `f23a097`, output in `turn3`. The exponential of the kernel's own did not remove the errors: single values still pass 1e-5 in 10 blocks instead of 13, up to 5.0e-5 in block 17. Its hypothesis is refuted as the main cause. It stays, because it is 0.004 to 0.010 ms faster up to 8 rows (0.002 to 0.005 slower at 16) and lowers the error in most blocks. Rows in f64 whose inputs are computed in f32 stay below 1e-5 in every block, so the inputs before the norm do not explain the errors either. The reference is itself 1.4e-5 from the f64 rows in block 10.
- 2026-12-24 · A simulation of the step in f32 (random heads, 29 tokens that resemble each other) gives errors of 3e-6 to 5e-6 for the kernel's formulas and for the reference's. An error of two to four units in the last place in the length of each key raises them to 1.5e-5 to 3e-5, with a root mean square of 2e-7 to 4e-7. Those are the figures of the real blocks.
- 2026-12-24 · Fourth turn, at `8f15fa0`, output in `turn4`. Dividing by the root changes nothing that matters: 12 blocks over the limit instead of 10, up to 5.4e-5. The hypothesis is refuted, and the library's reciprocal root stays. The cause of the single errors is not known.
- 2026-12-24 · Splash rounds the inputs, gates and outputs of its step to BF16 (`runtime/metal/kernels/common/gdn_primitives.h` 65-138 at `4250b866`). In a simulation with random heads those roundings give a root mean square of 2.7e-3 to 4.0e-3 and a largest error of 0.09 to 0.7. The limit of the check is [a question to the design](https://github.com/ddonofrio/lwie/issues/81#issuecomment-8045474626). Until it is answered the check keeps 1e-5 for the largest error, and fails.
- 2026-12-24 · [The design set the limit](https://github.com/ddonofrio/lwie/issues/81#issuecomment-8045529565): 1e-5 for the root mean square, 1e-4 for a single value. It and the review asked for the cause of the single errors.
- 2026-12-24 · Host runs in f32 against f64, on random rows with uneven channels. With exponents `a` near -0.5, the kernel's formulas and the reference's have the same errors: single values up to 1.3e-4 for both, and a median ratio of 0.98 between them. With `a` from -16 to -1 and `x` near -7, the kernel's are twice the reference's in the median and up to 15 times. The difference is one line. The kernel computed the decay `exp(a log(1 + e^x))` from the sum `1 + e^x`, which rounds the small part away. The reference uses `ln_1p`. At `x = -7` and `a = -16` each decay is wrong by 8e-7 of its value, always to the same side, and it is applied once for every token. After 200 tokens the state is wrong by 1.6e-4 in the root mean square and by up to 3.4e-3 in single values. With a series that keeps the small part the ratio is 1.0 again. A device test now holds the kernel to that, and the old formula fails it when both run as C++ on the CPU.
- The third hypothesis above looked at the exponential and the root, and the simulation behind it had only seen that some error adds up over the tokens. It took the length of the key for it.
- 2026-12-24 · Fifth turn, at `d159f7d`, output in `turn5`. **The decay was the cause.** Against the f32 reference the largest single error falls from 5.4e-5 to 1.3e-5, and 3 blocks pass 1e-5 (2, 28 and 32) instead of 12. Against the rows in f64 the kernel's largest error is 1.0e-5 (block 2) and the reference's is 1.4e-5 (block 10). The kernel's root mean square is at or below the reference's in all 30 blocks, at most 2.1e-7. Block 17 went from 5.5e-5 to 8.2e-6. Every error is within 2.2% of the bound of its value. The state still equals plain steps in every bit, and the times did not change. The check passes under the design's limit. Under the ticket's first limit of 1e-5 for the largest error, those three blocks would still fail.

## Next step

None for this step. [The fidelity gate of the plain step](https://github.com/ddonofrio/lwie/issues/87) shows the effect on the whole model.
