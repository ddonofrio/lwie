# Prepare the comparison of a smaller Qwen4 expert store

LWIE's process peaks up to 0.99 GB above Splash's on Qwen4, and the goal is to be ahead on every point. The rest of the engine has under 0.1 GB to give, so the memory would have to come from the expert store. [The memory report](../../benchmarks/results/qwen4-memory/README.md#below-splashs-at-every-length) now has the arithmetic: 135 to 679 slots fewer put the process below Splash's at every length, by two settings that exist already. The defaults stay as they were.

`Options::grow_under`, off, makes the store wait after a prompt until the system has taken the prompt's memory back. It should remove a peak of up to 0.15 GB. [The timing script](../../benchmarks/results/qwen4-prefix-reuse/steady_turns.py) has arms for two smaller stores and for a loan of the image model's room, and records wired memory. The example `store_sizes` counts the experts that each size misses over recorded routes.

The change of the store's growth kept the bits of a prompt in the emulator of the device. Nothing here has been timed on the Mac mini yet.
