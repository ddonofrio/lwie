# Run one token of Qwen4 through the whole model

[Issue #87](https://github.com/ddonofrio/lwie/issues/87) asked for the step that joins the pieces of [issues #78 to #86](https://github.com/ddonofrio/lwie/issues/41), and for the programs that compare it with Splash. [The guide](../../modules/apple-m5-pro/qwen4/plain-step.md) describes the result.

## Decisions

- **Two commands a step.** Block 0 goes to the device at once, and the rest once it is encoded and the n-gram rows have come. It was 0.3 ms faster than one command in every round.
- **Captures without a copy.** The mix of the next block writes the row that the draft reads straight into its place.
- **A lost pass runs again.** A wait that gives up leaves the recurrent state and the history as they were, so the same token runs again with host steps.
- **A small made model for the test.** It has the real shapes of a block, four blocks, 4,096 tokens and 24 experts that a router can choose. The device tests of the pieces already run on GitHub's Mac, which cannot hold the real model.
- **The plan takes its figure from the engine.** Splash's 169,672,704 bytes for this part became 124,567,328, which gives 26 more expert slots at the full context.

## Validation and open work

The test on the small model passes on the M5 Pro in every form, and in the Linux emulation. The real model passes the fidelity gate, and a step takes 12.8 ms. [The report](../../benchmarks/results/qwen4-plain-step/README.md) has the figures. Open: a paired run against Splash in [issue #95](https://github.com/ddonofrio/lwie/issues/95), and why a step with the host between the blocks takes 35 ms or more.
