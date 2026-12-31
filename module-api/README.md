# Native module interface

See [development](DEVELOPMENT.md) for the ABI tests. [The V1 interface](src/lib.rs) connects a host to a trusted native library. Each module implements `Module` and exports `lwie_module_v1` with `export_module!`. The host checks that symbol before creating an instance.

A call borrows a frame for its duration. Its operation is one JSON record. The optional token array travels as a pointer and count. During generation a synchronous callback receives token IDs and their exact bytes. Returning false requests cancellation. A single final reply carries a JSON result. Each allocator frees its own memory.

| Operation | Contract |
| --- | --- |
| `describe` | Hardware, architecture, identity and tunable settings |
| `probe` | Inspect a GGUF path and report compatibility before loading weights |
| `validate` | Check a load before the host replaces its resident model, and keep what the check read |
| `load` | Create one instance from what `validate` kept |
| `check` | Check the settings of a request without a prompt |
| `run` | Execute a request in the module, with optional borrowed token IDs |
| `embed` | Pool one vector per input with the resident weights. A module without embeddings refuses with `EMBEDDINGS_UNSUPPORTED` |
| `counter` | Read the tokenizer of a model into a handle of its own, without a weight |
| `count` | Count the tokens of the prompt that a `run` request would read, on such a handle. A module without it refuses with `COUNTING_UNSUPPORTED` |
| `close` | Release the module-owned instance and clear the handle |

## Failures

Every operation returns a `Fault`: a message and a `FaultKind`. The code that finds a failure sets its kind, and the kind crosses the boundary in the reply. No host reads the message to decide.

| Kind | Meaning |
| --- | --- |
| `Invalid` | The caller can correct it: a request, a setting or a file that one of them names |
| `Context` | The prompt is longer than the context |
| `Internal` | The module, the device or the system failed |

Write `Fault::invalid` or `Fault::internal`. An `io::Error` converts to `Internal`. Text has no conversion, so whoever writes a message also chooses the kind. `probe` and `Module::prepare` read the file and the settings that the caller names, so the modules of LWIE report what they find there as `Invalid`, a file that cannot be read included. A load or a pass that fails on the device is `Internal`.

## Operations

`validate` takes the path, the resolved settings, the template and the generation settings, and calls `Module::prepare`. That function completes every check whose result is known before a weight is read: the ranges of the settings, the files that they name, the tokenizer and the memory. The resident model of the host stays in memory meanwhile, so `prepare` reads metadata only. The `Prepared` value that it returns goes to `Module::load`, which starts with the most expensive step and reads no metadata twice. `load` without an accepted `validate` is an error, and each `validate` serves one `load`. What remains for `load` to report is a failure of the device, of the system or of a file that changed in between.

The host sends `check` when the application changes the settings of a loaded model. It carries the same `module`, `generation` and `template` fields as a `run` request. `Module::check` applies the rules that `run` applies to them and generates nothing. A module can refuse an empty prompt in `run`.

A module that provides embeddings lists `embeddings` in `describe` with its `dimensions` and `pooling` modes, and implements `Module::embed`. Text inputs arrive in `input`. Token inputs arrive concatenated in the borrowed array with their sizes in `lengths`. The module calls `Emit::vector` once per input, in order, with exactly `dimensions` unnormalized values, and the SDK ends the request at a vector of another size. The values cross the boundary as little-endian `f32` bytes, and `vector` reads them back exactly. Returning false from the callback cancels the remaining inputs. The [embeddings decision](../docs/architecture/embeddings.md) records the contract and its rationale.

The description of a numeric setting comes from one [`Domain`](src/lib.rs), and `Domain::admits` checks a value against the same numbers. `describe` writes `type`, `maximum` and either `minimum` or, when the bound itself is outside, `exclusive_minimum`. `disabled` is a value that turns the setting off and can be outside that range, and `nullable` says that null leaves the choice to the module. The SDK uses it for the generation settings and each module for its own.

A host that counts prompts opens a second handle with `counter`, which takes the path and the template, and sends it `count` with the fields of a `run` request. `Module::counter` returns a closure that is `Send`. It shares nothing with the loaded instance, so the host can call it on another thread while the instance generates. A handle holds a counter or a model, never both.

A manifest can list `features`. With `any-top-k` the SDK lets every `top_k` through, and 0 means the whole vocabulary. Without it a module gets 1 to 128. With `text-penalties` the presence and frequency penalties go from -2 to 2 and count the reply, `repeat_penalty` can be anything above 0 and counts the prompt too, and no `penalty_last_n` comes. Without it a penalty never favors a token.

A module with the feature `declared-output` keeps to what a `run` request declares about its reply: `response_format`, `tool_choice` and `parallel_tool_calls` in the chat completions format, and `strict` in each of `tools`. The SDK refuses a format or a forced call for a module without it. [`lwie-grammar`](../modules/grammar/README.md) turns these fields into the tokens that can follow. A schema that cannot be held is an error of `run` before the first token.

A module with the feature `token-scores` returns the uncertainty of single tokens, from the raw scores of the whole vocabulary, when a `run` request asks. The SDK refuses the request for a module without it. The fields of the request and the units are those of the [chat route](../daemon/README.md#token-scores), at the top level of the request. The result then holds

- with `logprobs: true`, `logprobs`: a list with an object per generated token, the end token included. Its fields are `id`, `position`, `bytes`, `logprob`, `rank`, `entropy`, `margin`, `phase` and, when `top_logprobs` is above 0, `top`, a list of `id`, `bytes` and `logprob`.
- with `lwie_prompt_logprobs: true`, `prompt_logprobs`: `first_position`, which is 1, and the columns `ids`, `bytes`, `logprob`, `rank`, `entropy` and `margin`, with an entry for each token of the prompt after the first.
- in both cases, `sampling`: the `generation` settings of the request, and `rule`, which says whether a declared output held the reply.

A host that wants the reasoning apart from the answer sets `mark_reasoning` in a `run` request. A module that knows it puts `<think>` before the first token of a reply that starts with reasoning, and `</think>` ends it. A module that does not know it changes nothing, and the host then passes the text on as it is.

The SDK sets `seeded` in a `run` request: true when the application or its client chose the seed, and false for the seed of the profile, for a new one that the SDK drew, or for none. `generation.seed` is null when the profile sets no seed and nobody chose one. The module then draws its own. A module whose fastest path does not repeat a reply uses the one that does only when it is true.

Use `output_budget` in `run` to fit the requested output within the context. A prompt that exceeds the capacity gives a `Context` fault with the shared message.

A host serializes calls to a given instance and keeps the library alive until the instance drops. A module is native code in the application's process. Install libraries from trusted sources in a dedicated location.

## Measure the call boundary

Run `cargo run --locked --release -p lwie-module-api --example boundary` on an idle machine. The [example](examples/boundary.rs) sends the same synthetic 100,000 input IDs through a direct function and a V1 entry linked into the executable. Each request delivers 1,024 callbacks. The entry uses a borrowed slice, a JSON command and a JSON reply.

After warm-up, 32 blocks alternate ABBA and BAAB. Each letter represents 500 requests. Report the median and range of the per-block difference in nanoseconds per request. This isolates control serialization, the entry call and token callbacks. Measure dynamic library selection, actual inference and client transport separately using the [module criteria](../modules/DEVELOPMENT.md).
