# Read Qwen4's tables again when the file cache has lost them

[Issue #243](https://github.com/ddonofrio/lwie/issues/243) asked whether a server that stays loaded slows down once the system's file cache loses the token embedding and the draft's two tables. It does: a cycle took 0.8% to 1.6% longer on the Mac mini, and another program that read 14 GB was enough to cause it.

[The rows of a table](../../modules/apple-m5-pro/qwen4/compute/src/token_rows.rs) now count the reads that come from the SSD. After 16 of them a thread reads the whole table again beside the reply, at most once in 5 seconds. With the cache lost before every reply, 0.4% to 0.6% of the loss is left. [The report](../../benchmarks/results/qwen4-memory/README.md#when-the-file-cache-loses-the-tables) has the figures.

A test covers when a table is read again. The tests of the streamed embedding and of the draft's links passed on the Mac mini. Open: the final form at 32,033 tokens and cold prompts of 512 and 100,000 tokens, which the next comparison of whole engines can take.
