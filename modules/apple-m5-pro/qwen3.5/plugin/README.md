# Native Qwen3.5 module

Read the [development guide](DEVELOPMENT.md) before changing this library. This crate packages the [compute library](../compute/README.md) behind the [native module boundary](../../../../module-api/README.md). The public entry point is `lwie_module_v1`. Build with `cargo build --release -p lwie-module-qwen35` from the repository root.

[The module](src/lib.rs) describes the device and available controls. [The Metal implementation](src/metal.rs) validates directories, prepares device resources, tokenizes text, applies sampling and advances the entire generation loop. The SDK supplies the profile's values on each call. Callbacks return token IDs and raw bytes so clients can preserve UTF-8 across token boundaries.

The context and prompt-processing mode apply at load. Attention, K/V sharing and matrix thresholds apply between requests. The default configuration uses automatic thresholds and FP16 prompt processing. A generic model name requires additional identity information. The module fingerprints the [GGUF header region](../../../../profiles/README.md) including tokenizer and template metadata.

For chat, the supplied profile selects the template. [The renderer](src/template.rs) follows the chat template stored in the GGUF. The `qwen35` template accepts one optional leading system or developer instruction. The `qwen35-merged-system` template joins consecutive leading instructions with newlines. Both accept user, assistant and tool messages in any order the stored template accepts, with at least one user query. An earlier answer contributes its visible text. An assistant turn after the last user query keeps its reasoning, from `reasoning_content` or the text before `</think>`.

Declared tools appear in the system block. Assistant `tool_calls` take objects as arguments and render in the template's `<tool_call>` format. Consecutive tool results share one user turn. [The tests](src/template/tests.rs) compare the single-turn renderings with llama.cpp's references and multi-turn tool conversations with the stored template rendered in Jinja.

With tools declared, [the call reader](src/tools.rs) delivers visible text as it is generated and withholds the output from the first `<tool_call>` after the reasoning. At completion the result lists the parsed calls in `tool_calls`. Parameter values follow the declared JSON schema types. Values without a declared type are read as JSON where possible and otherwise kept as strings. Output that does not form complete calls returns in `unparsed_text`.

A `response_format`, a forced call or a strict function gives the reply [a rule](../../../grammar/README.md), which says which tokens can follow. [The sampler](../compute/src/native_sampling.rs) then draws from the admitted tokens alone, at temperature 0 too. It starts from the candidates that it always selects, goes to 128 when those are too few, and reads the scores of the whole vocabulary when no 128 settle the draw. `Counts::whole` counts the last case. A request with a rule at temperature 0 also goes through the sampler, which leaves the fastest routes of a greedy prompt. That includes one whose only rule is a strict function. [A test](../compute/src/sample.rs) compares every draw with that of the whole masked vector.

## Multi-token prediction

The `mtp_head` load setting controls drafting. `auto`, the default, loads `nextn-only.gguf` from the model's directory, or from the directory a model symlink points to. The [preparation script](../../../../scripts/prediction_head.py) creates that file. A path selects another head, and a path that cannot be loaded fails the load. A damaged `nextn-only.gguf` also fails it. `off` serves plain steps. With `auto`, a missing head or a memory requirement above the device's recommended working set also serves plain steps. SDK `info` reports the choice and its reason under `device.speculation`, and `lwie status` prints it.

[The adaptive loop](../compute/src/mtp_session.rs) proposes tokens from the prediction head and from repeated text, and verifies them against the model in passes of up to eight positions. The verified tokens are the ones plain steps select, greedy or sampled. [One delivery path](src/delivery.rs) turns the tokens of both loops into text, tool calls and finish reasons. The result reports passes, proposals and accepted tokens per proposer under `speculation`.

The prompt runs exactly as it does without a head. The head prepares after the first token is delivered.

With a head and `attention_matrix=auto`, every position from 3,000 on goes to the matrix reader, in plain steps and in passes. It rounds queries to FP16, and it gives a row the same bits in a pass of any width as in a plain step. In seven prompts of 10,000 to 100,000 tokens the 1,024 greedy tokens were the same with either reader, drafted or not. A sampled reply can differ at a near tie. Of 7 sampled replies 3 part (tokens 459, 504 and 598), and of 38 greedy replies to one request none does. With 4 or 8 prose requests at once, greedy replies can differ too. Drafted replies took 4% to 5% less time at 10,000 tokens, 16% less at 50,000 and 26% less at 100,000 ([ATTN-04](../../../../.agents/investigations/attn-04.md)). `attention_matrix=off` keeps the exact chunked reader, which does not round them. An explicit value remains in effect. Requests for one or two tokens and `attention=legacy` run plain steps.

The `validate` operation checks the template, the tuning and generation settings, the tokenizer, the prediction head and the memory of the load before any weight is read. A model that is already loaded stays when one of them is refused. The module descriptor lists threshold forms, numeric bounds and enumerated choices for clients.

## Shared prompt prefixes

A request whose prompt starts like the previous one resumes after the part both share. [The session](../compute/src/native_prefix.rs) keeps the K/V slots in place and copies the recurrent states at up to three points of a prompt: its end, the end of the last user query and the end of the system block. The second point serves the next user query, which drops the earlier reasoning. The third serves another conversation with the same instructions. Each point moves back to the end of a full prompt block, 2,048 tokens for prompts over 2,048, so the tokens after it are processed again.

A resumed prompt runs the blocks a request from position zero would run after that point. [The plan](../compute/src/prefix.rs) reuses a copy only when the block width and kernels match, and state left by generated tokens never serves a prompt. A prompt of up to one full block, a reset, a changed prompt setting and `attention=legacy` with a prediction head start at position zero. The module keeps one sequence, so a request that shares nothing replaces the prefix.

Each copy takes about 53 MB, allocated when a prompt first needs it and used again by later prompts. Set `prefix_snapshots` between requests to keep 0 to 8 copies. Zero releases them and processes every prompt in full, which prompt measurements need. The reply reports `cached_tokens`, and `device.prefix_snapshot_bytes` reports the memory. When several clients share one daemon, that count and the latency reveal how much of a prompt matched the previous request, whoever sent it.

## Embeddings

The module pools one 4,096-value vector per input. It is the output-normalized hidden state of the final token, the vector that the vocabulary projection reads during generation. [The request reader](src/embeddings.rs) accepts texts or token IDs and the pooling mode `last`. Special spellings in a text parse as their tokens, and no token is added. Every input starts from a reset and may use the full context. The model learned to predict text, so measure the vectors for your task before you prefer them over a purpose-trained embedding model. The [embeddings decision](../../../../docs/architecture/embeddings.md) records the design and the device measurements.

## Model-local tuning

Use `prefill_width` at load to select the wide prompt block. Zero preserves automatic selection. Fixed widths are 1024, 2048 and 4096 tokens. `prefill_shared_blocks` sets how many neighbouring blocks of an FP16 prompt read one expansion of the weights. Zero, the default, selects four, or eight from 90,000 tokens on. While the prediction head and three prefix copies are loaded, it selects three from 7,169 to 32,000 tokens and six from 90,000 on. One turns sharing off. Outputs do not change. More blocks need more memory while a prompt runs. The `chunked_reader` session setting selects `auto`, `serial` or `split`. For example, `lwie -m omnicoder --set prefill-width=2048 --set chunked-reader=split` applies both explicitly. Use an ordinary load to retain automatic decisions. [Model-aware help](../../../../cli/README.md) lists the remaining controls.

## Native measurements

A prepared SDK request with `native_timing: true` captures the start and end of the synchronous prompt submission and the cost of native reset on the host monotonic clock. For this module the Metal submission includes the final vocabulary projection and fused greedy selection. The interval ends on return from that operation, before text decoding and delivery. The [benchmark adapter](../../../../sdk/examples/benchmark.rs) measures the subsequent delivery boundary independently. Ordinary generation keeps phase timing disabled.

The optional `bench-mtp` feature supports [fixed-depth prediction trials](../../../../benchmarks/omnicoder-mtp.md#measure-four-token-proposals). A greedy request with `native_timing: true` then takes the fixed-depth path. Every other request takes the adaptive loop of the standard build.
