# Take the weights of the streams from the norm in Qwen4 prompts

Date: 2026-12-26

It closes the two questions of [the note on small passes](2026-12-25-qwen4-short-route.md).

- **`mixinject` is on.** The norm of a mix computes the weights of the streams, and its first product has 256 outputs in place of 260. It saves 8 ms of 1,456 at 4,000 tokens and 2 of 400 at 1,025.
- **It changes the odds after a long prompt by rounding only.** Its rows are as near to those of plain steps as the older form's, and the fidelity gate passes ([QWEN4-78](../investigations/qwen4-78.md)).
- **The output matrices of the mixers take four SIMD groups in a threadgroup.** That saves about 1 ms at 4,000 tokens ([QWEN4-74](../investigations/qwen4-74.md)).
- **Neither shows a gain or a loss below 1,025 tokens**, so both run at every length. Four more processes at 257 to 1,025 tokens found one and four SIMD groups level.
- **Time products inside whole prompts.** Alone they heat the GPU to 100 °C in 19 s, and the testbed refuses the run.
