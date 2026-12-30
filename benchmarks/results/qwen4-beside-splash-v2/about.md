**What was measured.** LWIE 0.59.3-beta, commit [`49b680a86861cdd20a98cfbd6f7a500315b8183f`](https://github.com/ddonofrio/lwie/tree/49b680a86861cdd20a98cfbd6f7a500315b8183f) of `main` with its default settings, and Splash 1.9.1 at `4250b866`, both with Qwen4-35B-A3B UD-IQ4_XS, one request at a time, on a Mac mini with M5 Pro and 24 GB, on 30 December 2026. LWIE guesses with incoai's DFlash2 draft and Splash with the draft of its own launch. [The steady testbed](../../steady.md) watched the clock, with the fan at its maximum. This is one of the two series of the beta. [The other](../omnicoder-m5-pro-v5/report.md) measures Qwen3.5 beside llama.cpp at the same commit.

**Speed.** LWIE is ahead at every point: tokens a second, first token and whole request, on short prompts, on rewritten texts, on new texts of 64 to 129,000 tokens and on second turns.

**Replies behind each point.** Each engine made 8 in four processes, in mirrored order.

**Memory.** The project accepts up to 1 GB more than the other engine for the speed. The peak of LWIE's process is 0.69 to 0.79 GB above that of Splash on short prompts, 0.37 at 4,000 tokens, 0.65 at 32,000 and 0.31 at 100,000, and 0.09 GB below it at 129,000. The report also reads the wired memory of the whole Mac. There the difference is 0.61 to 1.38 GB, and it was 0.71 to 1.58 GB in [the series before](../qwen4-beside-splash/report.md).

**Refused processes.** The testbed refused the first process of Splash in `depth` twice in the morning, because the GPU reached 99 and 100 °C with the prompt of 129,000 tokens. The third one passed at 96 °C, and the limit and every other condition stayed as they were. The refused processes had read the spare new texts of that length, so the tools made further ones by the same method before the last process.

**Fidelity.** This commit passes [the fidelity protocol](../../qwen4-fidelity.md) through the passes of 16 replies of the served loop: 95.65% to 95.92% of first choices equal those of the reference, and 95.61% in the prompt pass. Splash agrees with itself on 96.44% of them.
