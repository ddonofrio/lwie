# Read Qwen4 prompts with faster kernels

Date: 2026-12-25 · [Pull request 179](https://github.com/ddonofrio/lwie/pull/179)

A prompt of 32,000 tokens took 22.9 s, against 12.56 in Splash. Six tickets wrote faster kernels for its stages, each with a switch, and one branch timed them together. It now takes 15.8 s ([report](../../benchmarks/results/qwen4-prompt/README.md)).

- **A form is on if whole prompts gain with it.** The time of a kernel alone decided nothing. Joined lists of blocks read fewer blocks and still lost 10% to 18%.
- **What gains nothing is off or gone.** Forms with an open question keep their switch. `router_staged` left the code.
- **`state_blocks` waits for the maintainer.** It saves about 3% more and passes the fidelity gate, but it changes how the recurrent state rounds.
- **The router starts a new sum every 64 inputs.** One FP32 sum over 2,048 inputs lost bits after a large channel, and the unit test on the M5 Pro found it ([QWEN4-77](../investigations/qwen4-77.md)). Its limit did not change.
- **The fidelity gate moved by 0.6 points between two routers that are equally exact.** It tells whether a form is good enough, and not which of two is better.

The device tests of the prompt and the fidelity gate pass on the Mac mini. GitHub's Mac has no matrix units, so it leaves them out. Splash stays 1.25 times as fast at 32,000 tokens, measured in another session.
