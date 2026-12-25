# Time Qwen4 prompts beside Splash

Date: 2026-12-25

[Issue #91](https://github.com/ddonofrio/lwie/issues/91) wants long prompts read as fast as Splash reads them. Until now the two engines ran in different sessions. [Four pairs in one session](../../benchmarks/results/qwen4-prompt/README.md#beside-splash) now give the plain state.

- **LWIE does not reach the goal at 100,000 tokens.** It takes 45.5 s against 42.9, and the interval of the difference stays above zero.
- **At 4,000 and 32,000 tokens nothing is settled.** LWIE's medians are 10% and 9% behind, inside the spread of the processes. The report does not call that a tie.
- **Up to 1,024 tokens LWIE's median is about half of Splash's.**
- **The figures belong to a joined tree.** It holds main and open pull requests. Main alone has not run beside Splash.

This changes documents only. [QWEN4-43](../investigations/qwen4-43.md) stays open.
