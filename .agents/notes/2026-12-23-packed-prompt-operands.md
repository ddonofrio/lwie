# Share weight expansions between prompt blocks

[Issue 28](https://github.com/ddonofrio/lwie/issues/28) asked for prompt products that read packed Q8_0 weights, first with exact FP16 values and then with int8 operands. Both were built and measured on the M5 Pro, and neither enters. The exact product is slower than staged FP16 weights in wide blocks. Int8 operands changed tokens in three of ten output comparisons.

The measurements showed that expanding the weights costs about 12% of a 10,000-token prompt and that hiding this work beside a product saves little. The engine now avoids it: up to four neighbouring blocks read one expansion of each tensor, or eight from 90,000 tokens on. The [encoder](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_shared.rs) records the blocks and interleaves them. Prompts of 500 to 100,000 tokens take 3% to 13% less time with bit-equal outputs and state. [SPLASH-02](../investigations/splash-02.md) holds every variant and its figures.

Two layouts exist because memory decides. Short prompts give each further block a workspace of its own. Longer ones hold the tensors of a whole layer and keep only 64 MB per further block. The planner takes the smaller.

Sharing is on by default, because the maintainer asks that whatever improves is. The kernels that lost are removed, and commit 1b45e0c keeps them.

The peer review found no output defect. It asked for the module setting `prefill_shared_blocks`, a check that no projection leaves the shared route, and a count that respects the memory allowance. Four blocks keep most of the gain and leave room for the prefix copies of issue 30.

Two checks of the prepared pair assumed that a prompt allocates nothing while it runs. They now expect exactly the shared workspace.

Lessons for the next measurement: macOS CI compiles the Metal source but its GPU cannot build these pipelines. A prompt timed after a long generation gives a biased time, so every timed prompt follows the same untimed one.
