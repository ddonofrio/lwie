# Leave the model's own block out of Qwen4's guesses

Issue [#144](https://github.com/ddonofrio/lwie/issues/144). The model has a prediction block of its own. Joined with the draft, it keeps 5 points more of the first guesses, which the replay prices at 3.3% more speed when sampling and 3.4% at temperature 0, before any cost.

## Decision

**It is not built.** On the Mac mini a stand-in of the block adds 0.39 ms to a cycle when sampling and 0.44 at temperature 0. With the estimated cost of the 348 expert slots that it takes, between -0.09 and +0.04 ms a cycle are left. With the interval of the block's worth it is -0.21 to +0.17 ms when sampling and -0.37 to +0.32 at temperature 0. So at temperature 0 the block is not shown to pay, and a gain of up to 1.8% is not excluded. [The report](../../benchmarks/results/qwen4-own-block/README.md#its-time-beside-the-draft) has every place that was tried.

## What was tried

- **34 cheaper forms**, with fewer experts, fewer rows or a short window. Each loses more guesses than it saves time.
- **Six places in the draft's command.** Sharing the draft's steps hides about a tenth of the block's time when sampling, and nothing at temperature 0. [Commit c0808b2e](https://github.com/ddonofrio/lwie/commit/c0808b2ec24790035af47ef61242fad1fc01c255) holds the program, and the rule that was written before its run.

[QWEN4-92](../investigations/qwen4-92.md) says when to open it again.
