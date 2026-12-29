# Reuse the start of a Qwen4 prompt by default, with one copy

[Issue #238](https://github.com/ddonofrio/lwie/issues/238) looked for a form of the copies that costs no generation rate. Three copies take 198 MB from the expert store and cost 0.5% of the rate at 32,000 tokens.

`prefix_snapshots` is now 1. The copy stands at the end of the prompt, which serves the next turn of a chat and each step of a chain of tool calls. `short_saving` goes from 434 to 384 MB, so 50 of the copy's 66 MB come from memory that stayed unused, and the store loses 10 slots or fewer up to about 45,000 tokens. The conversation keeps the memory of one copy between prompts, because new memory took 4 to 6 ms of each prompt.

Eight processes on the Mac mini show no loss of rate at 4,037 and 32,033 tokens, and the peak grows by 0.05 GB. [The report](../../benchmarks/results/qwen4-prefix-reuse/README.md#one-copy) has the figures and [QWEN4-46](../investigations/qwen4-46.md) the decision. The kept memory came after that run and is tested, not timed. Open: longer contexts, and the two other places for a copy, which could live in a file.
