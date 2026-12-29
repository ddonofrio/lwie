# Bring Qwen4's memory within 1 GB of Splash's

[Issue #241](https://github.com/ddonofrio/lwie/issues/241) asked for a peak at most 1 GB above Splash's. The comparison of the engines had found 1.12 to 1.35 GB up to 32,000 tokens.

The token embedding and the two tables that link the draft's guesses now stay in their files, with the rows used last in memory. That frees 574 MB. On contexts of up to 12,288 tokens 434 MB of the ceiling stay unused, and longer ones take them for keys and values. The settings `stream_embedding`, `stream_draft` and `short_saving` turn each part off.

The peak is 0.90 to 0.94 GB above Splash's at 82, 4,037 and 32,033 tokens. The first form made short contexts 0.2% to 0.3% slower. Reading the tables once after a load, so that the system's file cache has them, removed that in the mean of four processes. [The report](../../benchmarks/results/qwen4-memory/README.md) has the figures and [QWEN4-93](../investigations/qwen4-93.md) the reasoning.

28 device tests passed on the Mac mini at `080c521f1`. The read after the load came later and ran in the timed processes. Open: longer contexts with the change, and the three copies of a conversation, which stay off.
