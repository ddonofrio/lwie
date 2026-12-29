# Native Qwen4 module

To get the model and start it, follow [the guide](../guide.md). Read the [development guide](DEVELOPMENT.md) before changing this library. This crate packages the [compute library](../compute/README.md) behind the [native module boundary](../../../../module-api/README.md). The public entry point is `lwie_module_v1`. Build it with `cargo build --release -p lwie-module-qwen4` from the repository root.

| Operation | Result |
| --- | --- |
| `describe` | Identity, hardware, architecture and the load settings below |
| `probe` | Binds the model and returns `header_sha256`, `tensor_count`, the bytes of both files and the quantization |
| `validate` | Checks the settings and the template, `qwen4`, finds the draft, plans the memory and reads the tokenizer |
| `check` | Checks the sampling settings of a request |
| `load` | Reads the weights and the draft into memory, fills the expert store and returns the plan |
| `run` | Checks the request, builds its prompt and generates with [the speculation loop](../speculation.md). [It gives the same tokens](../../../../.agents/investigations/qwen4-45.md) as the engine's own program, at the same rate within 1% |
| `embed` | `This module does not provide embeddings` |

| Load setting | Default | Meaning |
| --- | --- | --- |
| `context` | 131072 | Tokens that the context can reach |
| `memory_ceiling` | 20030000000 | Bytes that the process stays under |
| `short_saving` | 384000000 | Bytes under the ceiling that stay unused while the context holds up to 12,288 tokens, to stay [within 1 GB of Splash's memory](../../../../benchmarks/results/qwen4-memory/README.md). Longer contexts take them for keys and values. 0 gives them to the experts |
| `stream_embedding` | true | Reads the rows of the token embedding from the model's file and holds those used last, 12 MB in place of 350 |
| `stream_draft` | true | The same for the draft's two tables of links, 18 MB in place of 254. The host then scores the links. [No loss of rate is shown](../../../../benchmarks/results/qwen4-memory/README.md#rate) as long as the system's file cache holds the tables. A load reads them once, and a table that the cache has lost [is read again](../../../../benchmarks/results/qwen4-memory/README.md#when-the-file-cache-loses-the-tables) beside a reply |
| `image_reserve` | 901939200 | Bytes left empty for an image model |
| `prefix_snapshots` | 1 | Copies of the recurrent state, 0 to 8, from which the next prompt can start. Each takes 66 MB. One lets [a follow-up turn](../prefix-reuse.md) read only what is new. Three also serve a new message after tool calls and the instructions of another conversation, and [cost 0.5% of the generation rate](../../../../benchmarks/results/qwen4-prefix-reuse/README.md) at 32,000 tokens. 0 reads every prompt from its first token |
| `draft` | `auto` | `auto` loads the folder `dflash2` beside the model, or beside the target of its link. A path loads that folder. `off` loads none |
| `expert_uses` | `auto` | [A small file](../expert-store.md#the-uses-of-earlier-replies) that remembers which experts the replies used, so that a load puts those in memory first. `auto` keeps one for each model in the directory of the service (`LWIE_HOME`, or `~/.lwie`), and none if that does not exist. A path names another file. `off` keeps none |
| `lookup` | 3 | From how many repeated tokens on [the text's own continuation](../speculation.md#guesses-copied-from-the-text) is a guess too, 3 to 64. 0 copies none |

A [draft folder](../draft.md) holds `config.json` and the weights. A missing `dflash2` gives a load without a draft, and its room goes to the experts. A damaged folder, or a named one that is missing, fails the validation, so a model that is already loaded stays. SDK `info` reports the draft or the reason for its absence in `device.speculation`, and `lwie status` prints it.

In [fresh processes](../../../../benchmarks/results/qwen4-miss-cost/README.md) the file of `expert_uses` gave 6% to 12% more tokens per second over the first 256 tokens, and 0.11 to 0.17 s less for the prompt, on the engine alone. It does not change the reply to a request with a seed. It holds no text, but it tells which experts the replies used, and so roughly what kind of text they were. Delete the file to forget them, or set `off`.

SDK `info` reports the plan in `device.plan`: the bytes of each part, the size of an extent of keys and values, and the expert slots at an empty and at a full context. [The compute guide](../compute/README.md#memory-plan) explains the parts. `device.experts` has the slots of the store and the experts that all requests routed and read, with the file of `expert_uses` in `uses` and the number of experts that it named at the load in `remembered`, `device.prefix` the copies that a prompt can keep and the bytes of one, `device.ngram_cache_bytes` the size of the n-gram cache, and `device.context` the tokens that a conversation can hold now.

`device.experts.mechanism` is `spin` when the kernels wait for the experts that are not in memory. It is `host_step`, which is slower, when the probe for that failed at the load, and `mechanism_reason` then says why. Other work that keeps the GPU busy for a second is enough. The service writes the reason to its log, and `lwie status` prints it. It tries again at the end of the load and after later replies, with pauses that double from 10 s. A request that arrives meanwhile cuts the try short. Once a try passes, `mechanism` says `spin`, and the step changes with the next request. The log keeps the reason of the load. The replies are right either way.

The context is one amount for keys and values, in extents of 4,096 tokens. A conversation takes an extent when it grows into it, and the expert store gives up the room. The last 16 places of the last extent belong to the rows of a pass, so a context of 131,072 tokens holds a conversation of 131,056. All but the last token of a prompt go through [the prompt pass](../prompt-pass.md). A client that leaves is noticed at the first token.

The [fingerprint](../../../../profiles/README.md) covers the header region of the first file. The [development note](../../../../.agents/notes/2026-12-24-qwen4-module-base.md) records the one of the supported file. [The profile](../../../../profiles/qwen4-35b-a3b.json) names it, and the SDK includes it.

## A request

[`serve::run`](src/serve.rs) takes a request through the same steps for any engine behind its `Engine` trait: sampling, prompt, budget, delivery, result.

- **Prompt.** [The renderer](src/prompt.rs) follows [the rules of Splash's prompt](../prompt.md). A request can hold `messages` with `tools`, a `prompt` text, or token IDs. A `prompt` text becomes ordinary tokens only.
- **Reasoning** is high by default. `reasoning_effort` takes `none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh` and `max`, and `enable_thinking: false` turns it off. `preserve_thinking: false` drops the reasoning of the turns before the last user message.
- **Text only.** A message with an image or another kind of part is refused.
- **Sampling.** Temperature, top_k, top_p, min_p and a seed. The [penalties](../head.md#penalties) work as in Splash: presence and frequency from -2 to 2 over the reply, and repetition above 0 over the prompt and the reply. They have no window, so `penalty_last_n` is refused.
- **Seed.** The profile sets none. A request without a seed takes a random one of 53 bits from the system for all its draws, and the result reports it in `seed`. A client that keeps numbers as doubles can hold it. The loop then learns from its timings which rows to check, and the rows decide which draws are used, so sending the reported seed again does not repeat that reply. A seed that the application or its client sends does repeat: no choice of rows reads the clock. The seed of a profile of your own starts the draws and does not make a reply repeat. With such a seed the loop keeps to its start costs. That cost no speed in a replay or in [the loop's first run](../../../../.agents/investigations/qwen4-42.md), and a paired comparison is still open. A request at temperature 0 without a seed takes the fastest form, and where two tokens are almost equal it can choose another one the next time.
- **Candidates.** top_k takes any number, and 0 or -1 for the whole vocabulary. The device selects up to 128 tokens for a row, and proves from the weight of the rest when those are enough. [The head's guide](../head.md#requests-with-a-large-top_k) has what a larger number costs.
- **Counters.** The result has the counters of the loop in `speculation`: `cycles`, `tokens` after the first one, `rows` checked, `pass_rows`, guesses `kept` by level, cycles with copied guesses (`matches`) and those of `kept` that were `copied`, `missing_experts`, `milliseconds` and the `start_costs` that chose the first rows. These are the [measured times](../../../../.agents/investigations/qwen4-40.md) of passes of 1 to 16 rows, and a rate that a replay gave, not yet a run of the loop. `prepare_ms` is the time to render the prompt and find its tokens, `session_ms` is the time to make the state of the request and `prompt_ms` the time to read its prompt, all inside the time to the first token. `pass_ms` and `step_ms` are the two parts of `prompt_ms`: the prompt pass and the step of the last token. `draft_window_ms` is the time in which the draft read the end of the prompt, after the first token.
- **Reuse.** A prompt that starts like the last request is read from [the end of the shared part](../prefix-reuse.md), and `cached_tokens` counts the tokens before that. `experts` has the slots after the reply and the experts that this request routed and read.
- **Length.** The profile sets `max_tokens` to the whole context, because a reply of the launch without a limit can use all that remains.
- **End.** `stop` at `<|endoftext|>` or `<|im_end|>`, also inside the reasoning, `length` at the budget, `cancelled` when the host refuses a token. [The delivery](src/delivery.rs) takes tokens one at a time, so the reply is the same for every number of tokens that a pass produces.
- **Reply text.** The reasoning comes first, then `</think>`, then the answer. An assistant message that comes back in this form is split again at its first `</think>`, unless it has `reasoning_content` or `reasoning`. This is a rule of LWIE. The [HTTP server](../../../../daemon/README.md#reasoning) asks for a mark before the reasoning and returns the two parts in separate fields, as Splash does.
- **Calls.** With tools in the request, the control token `<tool_call>` starts a call, also inside the reasoning. The client then receives `</think>` in its place. [Values](../../../grammar/src/calls.rs) follow the declared types. A broken call is delivered as text.
- **Declared output.** A `response_format`, a forced call or a strict function gives the reply [a rule](../../../grammar/README.md). [The loop](../speculation.md#a-reply-with-a-rule) asks it for each row that it checks.

Two differences from Splash remain in the [HTTP server](../../../../daemon/README.md), which serves every module. `tool_choice: none` leaves the tools out of the prompt, and a call in the history whose arguments are not an object is refused.
