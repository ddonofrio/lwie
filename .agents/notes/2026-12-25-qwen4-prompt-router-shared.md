# Share the weights of a prompt's router among four SIMD groups

Date: 2026-12-25

The router of a prompt took 1.28 s of a prompt of 99,000 tokens, more than twice the time of Splash's kernel in another session. It now keeps its weights in threadgroup memory, where four SIMD groups with 16 rows each share them, as Splash does. A prompt of 4,000 tokens takes 10 ms less and one of 1,025 tokens 2 ms ([report](../../benchmarks/results/qwen4-prompt-products/README.md#four-simd-groups-that-share-the-weights), [QWEN4-77](../investigations/qwen4-77.md)).

- **It is on by default**, as `router_shared`. The texts of the fidelity gate give the same bits as before, and the gate passes.
- **`router_two` stays** as the form to compare with. `plain_step prompt --arms best,best-router_shared` times both.
- **Open.** Prompts under 1,025 tokens are not timed with it.
