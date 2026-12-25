# Let a short Qwen4 prompt decide by its first blocks how it reads its experts

A prompt of fewer than 512 tokens waits for the routes of its first two blocks. `Probe::reads_ahead` then compares waiting for the routes of the others with reading all their absent experts ahead, and the pass takes the shorter one. The constants are times of the M5 Pro.

From a store that has not seen the text, the first token comes 45 ms sooner at 385 tokens and 72 to 87 at 449 to 511. From a warm one the pass goes on as before. [QWEN4-83](../investigations/qwen4-83.md) has the times and why longer prompts do not take it. `plain_step MODEL prompt` has the arms `probe-0`, `probe-1` and `probe-4`.
