# Keep Qwen4's expert store at its size

LWIE's process peaks up to 0.99 GB above Splash's on Qwen4. A store of about 8,700 slots in place of 9,400 brings it below at every length that was timed. It costs 0.6% to 4.7% of the rate, and the first token of a short prompt comes 0.03 to 0.07 s later.

The defaults stay as they are, because speed comes before memory in this project and up to 1 GB above Splash is allowed. [The memory report](../../benchmarks/results/qwen4-memory/README.md#a-smaller-store) has the figures, and the two settings that give the smaller store to a user who wants it.

[The timing script](../../benchmarks/results/qwen4-prefix-reuse/steady_turns.py) has an arm for each store and records wired memory. The example `store_sizes` counts the experts that each size misses over recorded routes.
