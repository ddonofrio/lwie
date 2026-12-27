# Share the weights of a prompt's router among four SIMD groups

Date: 2026-12-25

The router of a prompt took 1.28 s of a prompt of 99,000 tokens, more than twice the time of Splash's kernel in another session. It now keeps its weights in threadgroup memory, where four SIMD groups with 16 rows each share them, as Splash does. Most prompts of 65 to 769 tokens take 7 to 11 ms less, one of 1,025 tokens 1.4 ms and one of 4,000 tokens 3.2, with the fan at its maximum ([report](../../benchmarks/results/qwen4-prompt-products/README.md#four-simd-groups-that-share-the-weights), [QWEN4-77](../investigations/qwen4-77.md)).

- **It is on by default**, as `router_shared`. The texts of the fidelity gate give the same bits as before, and the gate passes.
- **`router_two` stays** as the form to compare with. `plain_step prompt --arms best,best-router_shared` times both.
- **One length gains nothing.** At 513 tokens the first token is level, and the cause is not known.
- **`router_staged` is no faster at any length** and leaves the code with the pull request of issue #211.
