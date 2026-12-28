# Keep the Qwen4 process below Splash's memory

LWIE's process peaks up to 0.99 GB above Splash's on Qwen4, and the goal is to be ahead on every point. The rest of the engine has under 0.1 GB to give, so the memory has to come from the expert store.

About 8,700 slots at every length keep the process below Splash's from short prompts to 129,000 tokens. The rate falls by 0.6% to 4.7%. The first token comes 0.03 to 0.07 s later on short prompts, and stays level from 4,800 tokens on. Two defaults of the module change to give that store: `memory_ceiling` from 20.03 to 19.80 GB and `short_saving` from 384 MB to the keys and values of a full context past 12,288 tokens. Setting both back gives the larger store. [The memory report](../../benchmarks/results/qwen4-memory/README.md#below-splashs-at-every-length) has the figures, with those of a loan of the image model's room, which goes the other way.

[The timing script](../../benchmarks/results/qwen4-prefix-reuse/steady_turns.py) has an arm for each and records wired memory. The example `store_sizes` counts the experts that each size misses over recorded routes. A test covers the one size of the store in the plan.
