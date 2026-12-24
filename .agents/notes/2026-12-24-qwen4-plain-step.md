# Run one token of Qwen4 through the whole model

[Issue #87](https://github.com/ddonofrio/lwie/issues/87) asked for the step that joins the pieces of [issues #78 to #86](https://github.com/ddonofrio/lwie/issues/41), and for the programs that compare it with Splash. [The guide](../../modules/apple-m5-pro/qwen4/plain-step.md) describes the result.

## Decisions

- **One command a step.** The n-gram rows arrive while the host encodes. The issue also asked to time two commands, so the early start is a form of the same step.
- **Captures without a copy.** The mix of the next block writes the row that the draft reads straight into its place.
- **A lost pass runs again.** A wait that gives up leaves the recurrent state and the history as they were, so the same token runs again with host steps.
- **A small made model for the test.** It has the real shapes of a block, four blocks, 4,096 tokens and 24 experts that a router can choose. The device tests of the pieces already run on GitHub's Mac, which cannot hold the real model.
- **The plan takes its figure from the engine.** Splash's 169,672,704 bytes for this part became 123,510,560, which gives 27 more expert slots at the full context.

## Validation and open work

The code type-checks for Apple silicon, and the small model gives rows of a usual size in the scalar reference. No device has run the step. [QWEN4-39](../investigations/qwen4-39.md) holds the protocol of the fidelity gate and the times.
