# QWEN4-45 · What does serving a Qwen4 request through the SDK and HTTP cost over the engine alone?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one request at a time · **Opened.** 2026-12-24

## Reason

[Issue #93](https://github.com/ddonofrio/lwie/issues/93) serves the engine of [issue #90](https://github.com/ddonofrio/lwie/issues/90) through the module interface. The comparison with Splash runs over HTTP, so the path between the client and the engine must not hide a gain.

## Explanation

| Field | Record |
| --- | --- |
| Observation | One call through the module boundary costs little beside a token ([BOUNDARY-01](boundary-01.md)). Qwen4 emits a token about every 9 ms at Splash's rate |
| Mechanism | A request adds the rendering and the tokenization of its prompt, and one callback for each token. Its tables take memory that experts could use. Competing explanation: the callback runs between two passes and delays the next command |
| Prediction | The tokenizer tables hold 11.0 MB. The prompt of 100,000 tokens is ready in less than 50 ms, against 40.82 s for Splash's first token at that length. The generation rate through the SDK and through HTTP stays within 1% of the example's |
| Limit of the gain | None is expected. This entry looks for a loss |
| Control | The example of issue #90 with the same token IDs and seed |
| Inputs | The four prompts of issue #42 and its prompt of 100,000 tokens |
| Invariants | The three routes give the same token IDs for the same seed |
| Falsifier | A rate more than 1% lower through the SDK or HTTP, with the range of the paired differences on one side of zero |
| Measurement | Alternating runs of the three routes on the Mac mini, with first token, tokens per second and peak footprint |
| Decision | A loss above the limit is located by route and removed before issue #95 compares the engines |

## Evidence

- Code: [the request](../../modules/apple-m5-pro/qwen4/plugin/src/serve.rs), [the prompt](../../modules/apple-m5-pro/qwen4/plugin/src/prompt.rs), [the delivery](../../modules/apple-m5-pro/qwen4/plugin/src/delivery.rs) and [the tokenizer](../../modules/apple-m5-pro/qwen4/compute/src/tokenizer/mod.rs)
- Tests: [requests on an engine that replays a script](../../modules/apple-m5-pro/qwen4/plugin/tests/serve.rs), [the loop over a counting target](../../modules/apple-m5-pro/qwen4/plugin/tests/generate.rs) and [token IDs](../../modules/apple-m5-pro/qwen4/plugin/tests/tokenizer.rs)
- On a shared Linux machine, not the target: 200,000 random texts, 9,987,629 bytes, gave the 6,721,063 IDs of the `tokenizers` package. The run took 1.52 s with the comparisons included, and the tables held 11,022,461 bytes.
- **Missing.** Every measurement on the Mac mini.

## History

- 2026-12-24 · Opened with the host part: prompt, profile, delivery and their tests. The engine is a stand-in.
- 2026-12-24 · Connected the speculation loop of issue #90, type-checked for Apple silicon. Added the tools for the three routes.
- 2026-12-24 · A request without a seed now draws a random one, so visits to a prompt are independent, as in Splash.
- 2026-12-25 · A load whose probe fails, as when other work holds the GPU, runs the slower host step. `device.experts.mechanism` and the log now say so, and the service repeats the probe. In the emulator the step changes to the faster one between two passes, with the same bits. A comparison refuses a load that is not `spin`.

## Next step

On the Mac, [run the three routes](../../modules/apple-m5-pro/qwen4/plugin/DEVELOPMENT.md#compare-the-routes), check their token IDs, and measure them.
