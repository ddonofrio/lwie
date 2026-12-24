# Build the host part of Qwen4 serving

[Issue #93](https://github.com/ddonofrio/lwie/issues/93) serves Qwen4 through the SDK and the HTTP server. This change holds the part that needs no device: [the tokenizer](../../modules/apple-m5-pro/qwen4/compute/src/tokenizer/mod.rs), [the prompt](../../modules/apple-m5-pro/qwen4/plugin/src/prompt.rs), [the delivery of the reply](../../modules/apple-m5-pro/qwen4/plugin/src/delivery.rs) and [the profile](../../profiles/qwen4-35b-a3b.json). [The module guide](../../modules/apple-m5-pro/qwen4/plugin/README.md#a-request) states what a request can hold. Generation is still refused.

## Choices

- **A tokenizer of its own.** Qwen3.5 splits text with the system's ICU, which only macOS has, and builds a map of strings. This one carries the character classes and keeps numbers in flat tables of 11.0 MB. Each 0.1 GB of the process is 59 expert slots.
- **Penalties are refused.** The issue offers that or a slow path. The launch uses none.
- **`max_tokens` is the context.** The launch sets no limit, and with high reasoning the 1,024 tokens of the other profiles would often end inside the reasoning.
- **The profile stays out of the SDK's list** until the module generates, so that a development build keeps refusing the file instead of replacing a working model.
- **A chosen seed is told apart from the profile's.** The loop of issue #90 needs a fixed choice of rows to repeat a reply, and expects the free choice to be faster. The SDK now says in each request whether someone chose the seed.
- **Calls are found by their control token**, so a message that only spells `<tool_call>` is no call.

## Validation and open work

The 20 text prompts of [the reference](../../modules/apple-m5-pro/qwen4/fixtures/prompts.json) render to their text and token IDs, and the one with an image is refused. 200,000 random texts get the IDs of the `tokenizers` package over the whole vocabulary. A reply is the same for passes of 1 to 16 tokens. All of it ran on Linux.

Open: the tokenizer on the real file, the connection to the engine, the store, cache and draft figures in `info`, and the cost of the boundary, in [QWEN4-45](../investigations/qwen4-45.md).
