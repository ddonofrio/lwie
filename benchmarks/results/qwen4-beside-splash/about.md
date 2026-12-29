**What was measured.** LWIE 0.58.1-alpha, commit [`b2469a754a26daabd43c5bb3aa6306a12029f484`](https://github.com/ddonofrio/lwie/tree/b2469a754a26daabd43c5bb3aa6306a12029f484) with its default settings, and Splash 1.9.1 at `4250b866`, both with Qwen4-35B-A3B UD-IQ4_XS, one request at a time, on a Mac mini with M5 Pro and 24 GB, on 28 December 2026. LWIE guesses with incoai's DFlash2 draft and Splash with the draft of its own launch. [The steady testbed](../../steady.md) watched the clock, with the fan at its maximum.

**The code.** Every figure is of commit `b2469a75`, which has the same files as `main` at [`8db3e809`](https://github.com/ddonofrio/lwie/tree/8db3e809c767b1adf7c0e154cfa79a65cb3ce1a5). Only the second turns are of `7fdbea4a8`, whose code is that of `main` at [`834964f1`](https://github.com/ddonofrio/lwie/tree/834964f18e8603a1e7fc1b2a5b370a2e8ca56f46). This later commit only changes which tokens of a prompt LWIE reuses, so the other points should not move. That is a reading of the code and not a measurement.

**Replies behind each point.** Each engine made them in four processes, in mirrored order: 8 up to 4,000 tokens, on the short prompts and on the rewritten texts, and 4 at 32,000, 100,000 and 129,000. The second turn has 8 at 4,000 tokens and 4 at 32,000.

**Memory.** LWIE's peak is 0.81 to 0.96 GB above Splash's on short prompts, 0.90 at 4,000 tokens, 0.99 at 32,000 and 0.39 at 100,000, and 0.06 GB below it at 129,000.

**Fidelity was not measured again.** [The series before](../qwen4-m5-pro/README.md) scored commit `0e2ab156`, which passed. By the code, what was turned on since then keeps the bits of the target model.
