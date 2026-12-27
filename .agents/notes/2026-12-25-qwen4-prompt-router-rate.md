# Bring the rows of a prompt's router nearer to the matrix units

Date: 2026-12-25

The router of a prompt does the same runs of the matrix units as Splash's kernel and took longer in another session. A count of both kernels found one difference, the way of the rows: LWIE reads twice the bytes, writes them once before, and comes back to a row only after 32 threadgroups ([QWEN4-91](../investigations/qwen4-91.md)).

- **Two changes won and are now a part of `router_shared`.** The tiles of the same rows run side by side, and each tile splits its own rows. The router's stage is 19% shorter, a prompt of 4,000 tokens takes 9 ms less and one of 32,000 takes 49 ms less ([report](../../benchmarks/results/qwen4-prompt-products/README.md#rows-that-stay-near-the-matrix-units)). No bit changes.
- **Three forms are not in the code.** `router_joined` lost, and `router_staged` wins at no length. `router_rounded` is faster still, but 11 of 4,992 rows take other experts, and it has not run the fidelity gates. Commit `0cdc4cdc` has them.
- **Open.** The device tests of the reduced kernel, and the lengths of 257 and 449 tokens, where the first run is not settled and the GPU works about 1% longer at 449.
