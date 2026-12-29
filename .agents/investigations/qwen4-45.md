# QWEN4-45 · What does serving a Qwen4 request through the SDK and HTTP cost over the engine alone?

**Status.** Confirmed for the rate and the token IDs of short prompts · **Stage.** Validation · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one request at a time, replies of 1,024 tokens · **Opened.** 2026-12-24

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
- On the Mac mini (Apple M5 Pro), 2026-12-25: the joined tree of every open Qwen4 piece at `beedbd15` with this module's status fields, commit `c35bbf1d`. The four prompts have 49, 38, 42 and 43 tokens. Each reply has 1,024 tokens at temperature 1 with seed 7, copied guesses from a match of 3 tokens, and no file of expert uses. In odd rounds the order was program, SDK, HTTP, and in even rounds the reverse.

| Prompt | Program, tokens/s, median of 4 | SDK against the program of its round, median (range) | HTTP, the same |
| --- | ---: | ---: | ---: |
| code | 155.94 | +0.26% (-0.02 to +0.52) | +0.10% (-0.03 to +0.40) |
| code-new | 181.56 | -0.01% (-0.43 to +0.36) | +0.29% (-1.32 to +1.14) |
| prose | 123.35 | -0.36% (-1.63 to +0.23) | -0.04% (-2.28 to +1.14) |
| prose-new | 142.51 | -0.82% (-2.18 to +0.28) | +0.04% (-2.39 to +0.84) |

- **Token IDs.** Equal in the three routes, all 1,024 of every prompt, in every round. `repeat` found all 20 replies equal that have to be: in a fresh process, after a hundred requests, after another kind of text, and after a prompt with the same start.
- **First token.** 0.17 to 0.38 s through the SDK and HTTP, for these short prompts. The program needed 1.9 s for the first prompt of its process in three of four rounds. The cause is unknown.
- **Processor.** `lwied` took 27.4 to 27.8 s for the four replies, and 4.42 s in one minute without requests, about 7% of a core. That is one measurement, close to the 6% to 7% that [the repeated residency request](../notes/2026-12-25-qwen4-resident.md) takes.
- **Memory.** The program's footprint was 19.17 to 19.18 GB. `footprint` shows 18 GB for `lwied`, rounded. Swap stayed level.
- **Limits.** The runs came before [the rule for a steady clock](../../benchmarks/steady.md), so the rates are provisional. The token IDs do not depend on it. Four rounds of one seed. The rate of a reply depends on its text, so these rates do not stand for other seeds and are no comparison with Splash.
- **A long prompt.** Rendering and tokenizing 100,030 tokens took 4.9 and 4.5 ms in two visits, under the predicted 50 ms. `session_ms` was 121 ms in the first visit of the process and 18 ms in the second ([report](../../benchmarks/results/qwen4-prefix-reuse/README.md#preparing-a-long-prompt)).

## History

- 2026-12-24 · Opened with the host part: prompt, profile, delivery and their tests. The engine is a stand-in.
- 2026-12-24 · Connected the speculation loop of issue #90, type-checked for Apple silicon. Added the tools for the three routes.
- 2026-12-24 · A request without a seed now draws a random one, so visits to a prompt are independent, as in Splash.
- 2026-12-25 · A load whose probe fails, as when other work holds the GPU, runs the slower host step. `device.experts.mechanism` and the log now say so, and the service repeats the probe. In the emulator the step changes to the faster one between two passes, with the same bits. A comparison refuses a load that is not `spin`.
- 2026-12-25 · Four rounds on the Mac mini. Every median difference is inside the limit of 1%, and every range holds zero. The largest losses were all in the first round.
- 2026-12-27 · Timed the preparation of a prompt of 100,000 tokens in the run of [QWEN4-46](qwen4-46.md).

## Decision

The route through the SDK or HTTP costs no measurable rate, so issue #95 can compare the engines over HTTP.

## Next step

None.
