# Native Qwen4 module

Read the [development guide](DEVELOPMENT.md) before changing this library. This crate packages the [compute library](../compute/README.md) behind the [native module boundary](../../../../module-api/README.md). The public entry point is `lwie_module_v1`. Build it with `cargo build --release -p lwie-module-qwen4` from the repository root.

| Operation | Result |
| --- | --- |
| `describe` | Identity, hardware, architecture and the load settings below |
| `probe` | Binds the model and returns `header_sha256`, `tensor_count`, the bytes of both files and the quantization |
| `validate` | Checks the settings and the template, `qwen4` |
| `load` | Plans the memory, reads the tokenizer and the dense weights into memory, and returns the plan |
| `run` | Checks the request and builds its prompt, then answers `Qwen4 execution is not available in this version` until the engine of [issue #90](https://github.com/ddonofrio/lwie/issues/90) takes it |
| `embed` | `This module does not provide embeddings` |

| Load setting | Default | Meaning |
| --- | --- | --- |
| `context` | 131072 | Tokens that the context can reach |
| `memory_ceiling` | 20030000000 | Bytes that the process stays under |
| `image_reserve` | 901939200 | Bytes left empty for an image model |
| `draft` | `auto` | `auto`, `off` or a folder. No draft loads yet. The plan keeps its room unless the setting is `off` |

SDK `info` reports the plan in `device.plan`: the bytes of each part, the size of an extent of keys and values, and the expert slots at an empty and at a full context. [The compute guide](../compute/README.md#memory-plan) explains the parts.

The [fingerprint](../../../../profiles/README.md) covers the header region of the first file. The [development note](../../../../.agents/notes/2026-12-24-qwen4-module-base.md) records the one of the supported file. [The profile](../../../../profiles/qwen4-35b-a3b.json) names it and joins the SDK's bundled profiles when the module generates.

## A request

[`serve::run`](src/serve.rs) takes a request through the same steps for any engine behind its `Engine` trait: sampling, prompt, budget, delivery, result.

- **Prompt.** [The renderer](src/prompt.rs) follows [the rules of Splash's prompt](../prompt.md). A request can hold `messages` with `tools`, a `prompt` text, or token IDs. A `prompt` text becomes ordinary tokens only.
- **Reasoning** is high by default. `reasoning_effort` takes `none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh` and `max`, and `enable_thinking: false` turns it off. `preserve_thinking: false` drops the reasoning of the turns before the last user message.
- **Text only.** A message with an image or another kind of part is refused.
- **Sampling.** Temperature, top_k, top_p, min_p and a seed. The head has no penalties, so a request with one is refused. A seed that the client chose asks for a reply that repeats, also when it equals the profile's. With the profile's seed the engine may follow its own timings. The slow path over all the scores could apply them, and no launch setting needs it.
- **Length.** The profile sets `max_tokens` to the whole context, because a reply of the launch without a limit can use all that remains.
- **End.** `stop` at `<|endoftext|>` or `<|im_end|>`, also inside the reasoning, `length` at the budget, `cancelled` when the host refuses a token. [The delivery](src/delivery.rs) takes tokens one at a time, so the reply is the same for every number of tokens that a pass produces.
- **Reply text.** The reasoning comes first, then `</think>`, then the answer. An assistant message that comes back in this form is split again at its first `</think>`, unless it has `reasoning_content` or `reasoning`. This is a rule of LWIE. Splash returns the two parts in separate fields.
- **Calls.** With tools in the request, the control token `<tool_call>` starts a call, also inside the reasoning. The client then receives `</think>` in its place. [Values](src/calls.rs) follow the declared types. A broken call is delivered as text.

Two differences from Splash remain in the [HTTP server](../../../../daemon/README.md), which serves every module. `tool_choice: none` leaves the tools out of the prompt, and a call in the history whose arguments are not an object is refused.
