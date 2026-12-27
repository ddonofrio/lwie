# The recurrent step

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

Thirty of the 40 blocks carry a recurrent state: 32 heads of 128 by 128 values in f32, 62.9 MB together. This note explains how one pass checks up to 16 rows of a tree against it. [The plan of a pass](compute/src/recurrent.rs) runs on the host, and [the kernel](compute/src/recurrent.metal) on the device. The formulas are in [the reference](compute/REFERENCE.md), and [the tests](compute/tests/recurrent.rs) hold the kernel to them.

## One read of the state for a pass

A pass does not know which of its rows will be kept, so it leaves the state in memory as it was before them. Each row goes on a tape instead: its raw queries, keys and values, the key and value that the state reads, and its two gates. Later passes read the kept rows from the tape.

A group of threads computes one value head.

1. A SIMD group takes a row. It applies the four taps and silu, norms the query and the key, and computes the gates. It tapes the row.
2. The same SIMD group takes the row's query back over the rows before it.
3. A SIMD group holds eight rows of the head's state in registers, a row over four lanes. If the plan says so, it applies the kept rows that wait and writes the state back. Then it multiplies the state by the query of each row.
4. A SIMD group norms and gates an output row.

## Outputs from the state before the pass

The update of a row is `S' = d S + β (v - d S k) kᵀ`. With `c = β (k · z)`, any product with the new state is one with the old state: `S' z = S (d (z - c k)) + c v`. So a query goes back over its own row and the rows before it in its branch, one after another. It ends as one query for the state before the pass and one factor for each value row on the way. The state is never updated for rows that may be refused, and a tree costs no more than a chain.

## When the state is written

A pass that does not write the state took as little as 0.30 ms at one row, against 0.53 for one that does. The rows that wait take most of that back in the passes that follow, so the mean falls by 0.04 to 0.07 ms. A pass stores it only when more than four kept rows wait, or when its own rows could fill the tape. Otherwise the queries go back over the waiting rows too. [QWEN4-48](../../../.agents/investigations/qwen4-48.md) has the measurements.

## Equal bits in the state

A kept row has to leave the same state whether it was checked alone, in a chain or in a tree, and whenever it is applied. So the kernel compiles without fast arithmetic, fuses only the operations written as fused, and adds the four lanes of a product in a fixed order. The tape keeps f32. On the real model the state equals that of plain steps in every bit, in all 30 blocks.

The outputs equal those of plain steps within rounding, up to about 1.1e-5 of the root mean square of the rows. They are not equal in every bit. They also depend, in the last bits, on how many rows wait when the pass runs. So two runs of a sequence give the same outputs only with the same passes and the same waiting rows, and a copy of a sequence needs its waiting rows too.

## The decay

The decay of a row is `exp(a log(1 + e^x))`. It multiplies the whole state once for every token, so an error in it adds up. Where `x` is far below zero the sum `1 + e^x` keeps few digits of `e^x`. The kernel therefore computes the logarithm from `e^x` itself, by a series, and has its own exponential. On the real model its rows are then as close to f64 as those of the reference in f32: at most 1.0e-5 of the root mean square in a single value, against 1.4e-5.

## The tape

The tape has 32 places. A row takes a free one, and a place is free when its row neither waits nor is among the last three tokens, which the taps read. One plan serves all the blocks. A sequence starts without clearing any memory: the first passes take an empty state, and taps before the first token read nothing.

The state and the tape of the 30 blocks take 118,210,560 bytes. [The memory plan](compute/README.md#memory-plan) counts them with the other buffers of a session.

## Short code

`Recurrent::short` builds the same step with loops in place of steps written out several times: one loop over queries, keys and values, one over the four taps, and one way back for a query at a time. Each sum keeps its order and its fused operations, so outputs and state have the same bits. A kernel with less code may start faster behind another one, as [the dense products](../../../.agents/investigations/qwen4-51.md) showed. It is off until [QWEN4-70](../../../.agents/investigations/qwen4-70.md) has times.

## Times

GPU milliseconds of the 30 blocks on the M5 Pro, two runs of 100 rounds, the step alone:

| Rows of the pass | State stored in every pass, mean | Up to four rows wait, mean |
| --- | --- | --- |
| 1 | 0.54 | 0.47 |
| 2 | 0.59 | 0.54 |
| 4 | 0.63 | 0.58 |
| 8 | 0.75 | 0.71 |
| 8, tree | 0.74 | 0.70 |
| 16 | 1.06 to 1.07 | 1.06 to 1.08 |
| 16, tree | 1.03 to 1.04 | 1.01 to 1.02 |

[QWEN4-33](../../../.agents/investigations/qwen4-33.md) compares this form with a walk of the tree in registers and with a copy of the state for each row. It also records the errors of single values against the reference and their cause.
