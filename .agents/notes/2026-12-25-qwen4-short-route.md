# Choose the experts of small Qwen4 passes with less code

Date: 2026-12-25

A pass pays for the code of its kernels, not only for their work ([issue #160](https://github.com/ddonofrio/lwie/issues/160), [QWEN4-65](../investigations/qwen4-65.md)).

- **The choice of the experts and the lists after it run in shorter loops for passes of 1 to 4 rows.** It saves 0.03 to 0.08 ms of a pass in all three texts and both runs, and keeps every bit. Larger passes gain nothing and keep the long form.
- **Shorter products lose**, so they stayed out.
- **LWIE's products of a prompt are level with Splash's** once the clock of the GPU holds. `dense_time beside` compares them matrix by matrix.
- **A mix can take the weights of its streams from the norm** (`mixinject`). It saves 8 ms of 1,465 at 4,000 tokens, but it changes the odds after the prompt more than expected, so it stays off until a comparison with plain steps.

Open: that comparison, and four SIMD groups for the output matrices of a prompt.
