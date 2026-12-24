# The recurrent step

Thirty of the 40 blocks carry a recurrent state: 32 heads of 128 by 128 values in f32, 62.9 MB together. This note explains how one pass checks up to 16 rows of a tree against it. [The plan of a pass](compute/src/recurrent.rs) runs on the host, and [the kernel](compute/src/recurrent.metal) on the device. The formulas are in [the reference](compute/REFERENCE.md), and [the tests](compute/tests/recurrent.rs) hold the kernel to them.

## One read of the state for a pass

A pass does not know which of its rows will be kept, so it leaves the state in memory as it was before them. Each row goes on a tape instead: its raw queries, keys and values, the key and value that the state reads, and its two gates. The next pass applies the kept rows from the tape and then reads the state for its own rows.

A group of threads computes one value head.

1. A SIMD group takes a row. It applies the four taps and silu, norms the query and the key, and computes the gates. It tapes the row.
2. A SIMD group holds eight rows of the head's state in registers, a row over four lanes. It applies the kept rows that wait, writes the state back if the plan says so, and walks the tree.
3. A SIMD group norms and gates an output row.

## The walk

The update of a row is `S' = d S + β (v - d S k) kᵀ`, and its output is `S' q / sqrt(128)`. That equals `d (S q) + β (v - d S k) (k q)`, so a row's output comes from two products with the state before it. The order differs from the reference's, so the two agree within a limit and not in every bit. Only a row that another row follows has to update the registers.

The host orders the rows so that few states wait to be restored. At each node the rows without followers go first. Of the others, the one with the most rows below goes last, because nothing has to come back after it. A chain saves no state, a tree of eight rows at most one, and a tree of 16 at most two.

## Equal bits

A kept row has to leave the same state whether it was checked alone, in a chain or in a tree, and whether it is applied now or later. So the kernel compiles without fast arithmetic, fuses only the operations written as fused, and adds the four lanes of a product in a fixed order. The tape keeps f32.

## The tape

The tape has 32 places. A row takes a free one, and a place is free when its row neither waits nor is among the last three tokens, which the taps read. One plan serves all the blocks. A sequence starts without clearing any memory: the first passes take an empty state, and taps before the first token read nothing.

The state and the tape of the 30 blocks take 118,210,560 bytes. [The memory plan](compute/README.md#memory-plan) counts them with the other buffers of a session.

## Open measurements

[QWEN4-33](../../../.agents/investigations/qwen4-33.md) compares the walk with a copy of the state for each row. [QWEN4-48](../../../.agents/investigations/qwen4-48.md) asks how many kept rows should wait before the state is written.
