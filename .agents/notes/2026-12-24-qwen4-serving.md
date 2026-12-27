# Serve Qwen4 through the SDK and HTTP

[Issue #93](https://github.com/ddonofrio/lwie/issues/93) serves Qwen4 through the SDK and the HTTP server. This change holds [the tokenizer](../../modules/apple-m5-pro/qwen4/compute/src/tokenizer/mod.rs), [the prompt](../../modules/apple-m5-pro/qwen4/plugin/src/prompt.rs), [the delivery of the reply](../../modules/apple-m5-pro/qwen4/plugin/src/delivery.rs) and [the profile](../../profiles/qwen4-35b-a3b.json). [The module guide](../../modules/apple-m5-pro/qwen4/plugin/README.md#a-request) states what a request can hold. [The connection](../../modules/apple-m5-pro/qwen4/plugin/src/generate.rs) hands a request to the speculation loop of issue #90. [A run on the Mac mini](../investigations/qwen4-45.md) compared it with the engine's own program.

## Choices

- **A tokenizer of its own.** Qwen3.5 splits text with the system's ICU, which only macOS has, and builds a map of strings. This one carries the character classes and keeps numbers in flat tables of 11.0 MB. Each 0.1 GB of the process is 59 expert slots.
- **Penalties are refused.** The issue offers that or a slow path. The launch uses none.
- **`max_tokens` is the context.** The launch sets no limit, and with high reasoning the 1,024 tokens of the other profiles would often end inside the reasoning.
- **The SDK includes the profile** since the module has generated on the device. Before that a development build refused the file.
- **A request without a seed draws a random one**, as Splash does, and reports it. [Issue #93](https://github.com/ddonofrio/lwie/issues/93) decides this, because visits that share a seed are not independent samples. The SDK accepts a profile without a seed. The profiles that set one keep it.
- **Only a seed that the application sends makes a reply repeat.** The loop of issue #90 needs a fixed choice of rows for that, and expects the free choice to be faster. The SDK says in each request whether someone chose the seed.
- **The context is 2,051 tokens for now**, the most that the attention reads without choosing blocks. The engine can choose them since issue #92, and [issue #94](https://github.com/ddonofrio/lwie/issues/94) connects longer conversations here together with the prompt pass. The module reports that figure, so a client gets the usual context error in place of a failure in the middle of a reply.
- **The store takes the slots of that context** and gives none back while one grows. With longer conversations it has to give slots back, or it starts with those of the full context.
- **The device selects as many tokens as top_k asks**, up to the 128 that the SDK accepts, so a request with the launch's 20 does not pay for more.
- **The file of expert uses is on by default.** It gave 6% to 12% more speed at the start of a process in [issue #131](https://github.com/ddonofrio/lwie/issues/131). It lies in the private directory of the service, because it tells roughly what the replies were about, and a machine without that directory keeps none.
- **Calls are found by their control token**, so a message that only spells `<tool_call>` is no call.

## Validation and open work

The 20 text prompts of [the reference](../../modules/apple-m5-pro/qwen4/fixtures/prompts.json) render to their text and token IDs, and the one with an image is refused. 200,000 random texts get the IDs of the `tokenizers` package over the whole vocabulary. A reply is the same for passes of 1 to 16 tokens. All of it ran on Linux.

The reply through the real loop over a counting target ends at the stop token, at the budget and where the caller leaves. [`routes.py`](../../benchmarks/tools/routes.py) and the [SDK example](../../sdk/examples/ids.rs) gave the same IDs with the test module of the service. [`splash.py`](../../benchmarks/tools/splash.py) can measure `lwied` with the footprint sampler of the Splash baseline, as the comparison of issue #95 does.

On the Mac mini the engine's program, the SDK and HTTP gave equal token IDs, and a seed repeated its reply after other traffic. [QWEN4-45](../investigations/qwen4-45.md) has the runs.

Open: the time to prepare a long prompt, once issue #94 connects long contexts.
