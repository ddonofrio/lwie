# Measure a smaller Qwen4 expert store

LWIE's process peaks up to 0.99 GB above Splash's on Qwen4, and the goal is to be ahead on every point. The rest of the engine has under 0.1 GB to give, so the memory has to come from the expert store.

About 8,700 slots at every length keep the process below Splash's from 4,800 to 110,000 tokens. The rate falls by 1.0% to 4.3% and the first token stays level. Two settings give that store, and the defaults stay as they were until the maintainer decides. [The memory report](../../benchmarks/results/qwen4-memory/README.md#below-splashs-at-every-length) has the figures, with those of a loan of the image model's room, which goes the other way.

[The timing script](../../benchmarks/results/qwen4-prefix-reuse/steady_turns.py) has an arm for each and records wired memory. The example `store_sizes` counts the experts that each size misses over recorded routes. A test covers a store of one size in the plan.
