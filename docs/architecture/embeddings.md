# Embeddings from the resident model

**Decision.** LWIE serves embeddings from the weights that already serve generation. A module pools one vector per input inside its own execution path. The host carries the vectors to OpenAI-compatible clients on a second listener. One model, one process and one copy of the weights serve both.

This record answers [issue 23](https://github.com/ddonofrio/lwie/issues/23). The investigation journal tracks it as [EMBED-01](../../.agents/investigations/embed-01.md). It has three parts: the contract that ships in 0.2.0-alpha, the plan for the Qwen3.5 module on Apple M5 Pro, and the measurements that remain open. Every statement about the device is a reading of the code at `ea92652`. **No inference, benchmark or device check ran for this record.** Each device claim stays open until its measurement lands, as the [module criteria](../../modules/DEVELOPMENT.md) require.

| Part | State |
| --- | --- |
| `embed` operation in the [module interface](../../module-api/README.md) | Shipped, tested on Linux with synthetic modules |
| `Engine::embed` and `normalize` in the [SDK](../../sdk/README.md#embeddings) | Shipped, tested on Linux |
| `POST /v1/embeddings` and the second listener in the [daemon](../../daemon/README.md#embeddings) | Shipped, off by default, tested on Linux with the fixture module |
| Embeddings in the Qwen3.5 module | Planned below. The module reports no embeddings |
| Correctness, memory and speed on Apple M5 Pro | Open. Protocol below |
| Turning the service on by default | Open. Depends on the device evidence |

## Findings

### The hidden state is already there

The decode schedule ends every token with the output normalization. In [`encode_hidden`](../../modules/apple-m5-pro/qwen3.5/compute/src/forward.rs), the last layer's fused [residual and RMS kernel](../../modules/apple-m5-pro/qwen3.5/compute/src/residual_rms.metal) uses `bindings.output_norm` and writes 4,096 FP32 values to `workspace.ffn().normalized`. The [workspace](../../modules/apple-m5-pro/qwen3.5/compute/src/decode_workspace.rs) gives the output head the same range as `output().normalized`. The vocabulary projection reads that vector and nothing else.

The reference engine takes its embeddings from the same point. At the pinned llama.cpp commit `7b923e60af99239b876f33c192b736623ab573cf`, `src/models/qwen35.cpp` applies `output_norm`, names the result `result_norm` and assigns it to `res->t_embd` before the output head. Pooling then selects rows of that tensor in `llm_graph_context::build_pooling`.

So the embedding of a text with last-token pooling is the content of `normalized` after the final input token. The module computes it on every generation request today and discards it after the vocabulary selection. The MTP head already copies this row with [`encode_keep`](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs), which confirms that the range is stable at the end of a step.

### Last-token pooling costs a prompt pass without the vocabulary selection

The [prompt planner](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs) always leaves the final input ID to the token path (`encode_with_width` retains at least the last ID). In [`consume`](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) and in the hybrid [`execute`](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs), that final position runs `encode_greedy`, which is `encode_token` followed by the vocabulary selection. An embedding request replaces `encode_greedy` with `encode_token` for the final position and reads 16,384 bytes from shared memory.

Earlier positions need no change. Without an MTP head a block stops its last layer at the K/V write (`complete = head.is_some()` in `Workspace::encode`), and the fast prompt routes stay eligible (`share`, `direct_half_activation`, `single_register` and `recurrent_inputs` all require `head.is_none()`). The prompt work of an embedding request therefore equals the prompt work of a generation request with the same IDs. Expected cost per input: one reset, one prompt pass, no vocabulary selection.

### Mean pooling needs new device work and is slower

Mean pooling needs the final normalized state of every position. A block produces those rows only when its last layer completes, which today happens only for an MTP head (`HeadFeed`). That mode turns off the four fast routes listed above and adds the last layer's attention and feed-forward work for every position. It also needs a new kernel that accumulates the rows of the `norm` plane, plus the same accumulation for the serial tail. The module plan below starts with last-token pooling and keeps mean pooling as a separate, measured change.

### Request state is already isolated

The [plugin](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs) resets the model before every request after the first (`if self.used { self.model.reset()? }`). The daemon [worker](../../daemon/src/worker.rs) runs one job at a time on the engine thread. An embedding request that resets, runs its prompt and returns leaves nothing that the next generation request can read: `reset` zeroes the recurrent state and convolution history, and every active K/V slot is written before it is read. Generation holds no state across requests today, so an embedding request between two generation requests changes neither.

This holds only while each generation request starts from a reset. A future prompt-prefix cache would hold state between requests, and an embedding request on the same sequence would evict it. That change needs the second sequence described under [scheduling](#scheduling-and-isolation).

### The weights stay single

The embedding path uses the resident `NativeModel`: its buffers, pipelines and queue. It allocates no weight buffer. Its only allocations are the prompt scratch that generation allocates for the same prompt length (`allocate_blocked_prefill`, FP16 staging) and a 16 KiB host vector per input. Idle availability costs one listener socket and no GPU work.

### A generative checkpoint gives weak semantic vectors

Extraction is not training. OmniCoder-9B and Qwen3.5-9B learned to predict the next token. Their last hidden state encodes that prediction, not sentence similarity. Purpose-trained models such as Qwen3-Embedding start from the same family of decoders and then train contrastively, with an instruction format and the end token as the pooled position ([Qwen3 Embedding paper](https://arxiv.org/abs/2506.05176)). Vectors from an untuned decoder tend to sit close together, so cosine scores between unrelated texts stay high and ranking quality is lower.

The service is useful where the same model's own representation is wanted, or where a client needs any embedding without loading a second model. Document it as extraction. Measure retrieval or similarity quality separately before recommending it over a purpose-trained model.

## Reference behavior

Read from llama.cpp at the pinned commit. The service matches these points unless noted.

| Topic | llama.cpp server | LWIE 0.2.0-alpha |
| --- | --- | --- |
| Source vector | `result_norm`, after the output normalization | Module's choice; the Qwen3.5 plan uses the same point |
| Pooling | From GGUF metadata or `--pooling`. A model without metadata resolves to `none`, and `/v1/embeddings` rejects `none` | Module reports its modes. Qwen3.5 plan: `last` |
| Normalization | `embd_normalize` 2 by default: divide by the Euclidean norm, accumulated in `double`. Zero stays zero | Same arithmetic in `lwie::normalize`. Always applied on the HTTP route |
| Tokenization | `add_special` and `parse_special` both true | Open decision, see below |
| Input shapes | String, list of strings, list of token IDs, list of token ID lists | Same |
| `encoding_format` | `float` or `base64` of the native 32-bit values | Same, little-endian |
| Response | `object`, `data[].embedding`, `index`, `model`, `usage.prompt_tokens`, `usage.total_tokens` | Same |
| Availability | `--embeddings` restricts the server to the embedding use case | Generation and embeddings stay available together |
| Chunking | Last-token pooling can split a prompt across batches | One prompt pass per input |

The OpenAI Python client sends `encoding_format: "base64"` when the caller names none, so base64 is the common path. The module returns raw `f32` bytes through the existing token callback, and the daemon encodes those bytes directly. A vector reaches a base64 client without a decimal round trip.

## The contract in 0.2.0-alpha

**Module interface.** `describe` may list `"embeddings": {"dimensions": N, "pooling": ["last"]}`. The [`embed` operation](../../module-api/src/lib.rs) takes texts in `input`, or token inputs concatenated in the borrowed ID array with their sizes in `lengths`, plus the module's session settings in `module`. The module calls `Emit::vector(index, values)` once per input, in order, with unnormalized values. A false return cancels the remaining inputs. The final reply carries `prompt_tokens`, `dimensions` and `pooling`. The V1 frame is unchanged: vectors travel as bytes through the callback that carries token bytes during generation. `Module::embed` has a default body that returns `EMBEDDINGS_UNSUPPORTED`, so existing modules compile unchanged.

**SDK.** `Engine::embed(&request, &ids, &mut sink)` checks that the resident configuration lists `embeddings`, sends the session settings and forwards each vector as `&[f32]`. `Engine::info` exposes the module's `embeddings` descriptor. `lwie::normalize` scales to unit length.

**Daemon.** The [policy](../../control/src/lib.rs) has `embeddings.enabled` (default false) and `embeddings.listen` (default `127.0.0.1:8081`). When enabled, the daemon binds the second listener at startup and serves [`POST /v1/embeddings`](../../daemon/src/embeddings.rs) on both listeners. The second listener also serves `/health` and the model routes, and lists a model only if its module provides embeddings. An embedding request is one job in the existing queue, with the `inference` permission. The worker normalizes each vector, rejects non-finite values and checks the count.

Decisions taken in this contract, each cheap to change:

- **Listener lifetime.** The listener opens at daemon start and stays open across load, replacement and eject. Without a capable resident model the route returns 404 and the catalog is empty, as the main listener does. This gives one place and time for a port conflict and keeps the address in `lwie status` from the start. The alternative binds on load and closes on eject; clients then see a refused connection between models, and a conflict appears in the middle of a load.
- **Port conflict.** Generation owns the service. If the embeddings address is unavailable, the daemon logs the reason, reports it in the status and keeps the route on the main address.
- **Both listeners serve the route.** A client with one base URL works, and a client configured the llama.cpp way with a second URL works.
- **Unsupported model.** The route returns HTTP 400 with the module's message. The embeddings catalog lists nothing.
- **`dimensions`.** Accepted only when equal to the model's size. Truncation has no trained meaning for these vectors.
- **Off by default.** No shipped module provides embeddings yet. A listener that can serve nothing stays closed. Turn the default on in the change that qualifies the Qwen3.5 module, after the measurements below.

## Plan for the Qwen3.5 module

Follow the [project workflow](../../DEVELOPMENT.md) and the [module criteria](../../modules/DEVELOPMENT.md). Write each test first. All steps run on Apple M5 Pro.

### 1. Compute: return the final hidden state

In [`native_model.rs`](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) add `pub fn hidden(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>>`.

- Share `consume`'s checks (capacity, nonempty, poisoned, vocabulary range) and its three routes. Give `consume` and `hybrid::execute` a parameter that selects the last position's encoder: `encode_greedy` for generation, `encode_token` for embeddings. The two call sites are the serial loop in `consume` and the tail loop at the end of `execute`.
- Keep `_plain_prefill` true and `head` `None`, so the prompt takes the same routes as generation.
- After `command.finish()`, read `WIDTH * 4` bytes at `self.bindings.workspace.ffn().normalized.start` with `buffer_bytes`, convert from little-endian, set `self.position = end` and clear `poisoned`. Mirror `read_selected_token`.
- Skip the sampler's `stage` call. The caller resets before the next request.
- The step-profile branch (`LWIE_STEP_PROFILE`) stays on the generation path only.

Device tests in the compute crate, marked ignored like the other model checks and run with `LWIE_TEST_GGUF`:

- `hidden(ids)` equals, bit for bit, the bytes of `normalized` captured after `greedy(ids)` on a fresh session, for prompts of 1, 16, 17, 256, 257, 1,025, 2,049 and 4,097 IDs. These sizes cross `prefill::MIN_PROMPT` (17), `hybrid::MIN_PROMPT` (257) and the wide block widths.
- `hidden` twice with a reset between gives identical bytes.
- `greedy` output IDs for a fixed prompt are identical before and after an interleaved `hidden` call with resets. This is the isolation check.
- `metal_allocated_bytes()` after `hidden` equals its value after `greedy` on the same prompt.

### 2. Plugin: implement `embed`

In the [plugin](../../modules/apple-m5-pro/qwen3.5/plugin/src/lib.rs) add `"embeddings": {"dimensions": 4096, "pooling": ["last"]}` to `describe` and implement `Module::embed`. In [`metal.rs`](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs) add `State::embed`:

1. Parse `settings(&req["module"])` and apply the session controls exactly as `run` does (`set_chunked_reader`, `set_attention_path`, `set_kv_sharing`, `set_matrix_reader`, `set_prefill_attention`).
2. Call `set_sampling(None)`. An active sampler disables `single_register` and `recurrent_inputs` in the hybrid route, and generation sets its own sampler on its next request.
3. Split the inputs: texts from `req["input"]`, or `ids` by `req["lengths"]`. Reject a `pooling` other than `last`.
4. For each input: tokenize a text, check the size with `output_budget(capacity, n, 1)` so a long input returns the shared `CONTEXT_EXCEEDED` wording, reset when `self.used`, set `self.used`, call `model.hidden`, then `emit.vector(index, &values)`. Stop with an error when the callback returns false.
5. Reply `{"prompt_tokens", "dimensions": 4096, "pooling": "last", "device": status}`.
6. With the `bench-mtp` head loaded, return an error. That build measures fixed-depth prediction only.

Check every input's size before the first device call, so a request with one long input fails before any work.

### 3. Qualify and turn on the default

Run the [measurements](#measurements-on-apple-m5-pro). Then set `embeddings.enabled` to true by default in [`control/src/lib.rs`](../../control/src/lib.rs), update the [service guide](../../daemon/README.md#embeddings), and record the evidence in the Qwen3.5 guides and a dated note.

## Scheduling and isolation

**Stage 1, in this contract: one queue.** Embedding and generation jobs share the worker's queue of 16. Both sockets accept requests at any time. Execution is serial on the engine thread, in arrival order. An embedding request behind a generation waits for that generation to finish. A generation behind a batch of embeddings waits for the batch. With the measured rates of the [v0.0.1 report](../../benchmarks/results/omnicoder-m5-pro-v2/report.md) (about 850 input tokens/s at 110K and about 88 generated tokens/s at 10K), a 1,024-token answer occupies the worker for roughly 12 s after its prompt, and that is the longest wait a default generation adds to an embedding. These figures come from generation runs. Short-prompt embedding rates are unmeasured.

This stage needs no change to scheduling or the ABI, adds no memory and cannot affect generation when no embedding request arrives.

**Cancellation.** A disconnected embeddings client cancels between inputs, when the worker sees the closed reply channel in the vector callback. One input is one Metal command and runs to completion, as a generation prompt does today.

**Context.** Each input may use the full loaded context. The limit is per input.

**Stage 2, only if measurements justify it: interleave at token boundaries.** To let a short embedding request run during a long generation, the module needs a second sequence with its own recurrent state and K/V, and the generation loop needs a point where it yields. Three facts from the code set the cost:

- **Memory.** [`DecodeWorkspace::with_sequences`](../../modules/apple-m5-pro/qwen3.5/compute/src/decode_workspace.rs) gives every sequence the same capacity. One sequence holds 8 attention layers × 2 caches × capacity × 2,048 bytes of FP16 K/V, plus about 52.7 MB of recurrent state. At the default context of 102,400 that is 3.36 GB of K/V for a second sequence. A usable design needs a capacity per sequence, for example 8,192 positions (268 MB) for the embeddings lane.
- **Generation defaults.** A session with two sequences changes generation today: `PairOptions::for_session(2)` enables the paired options, and the `single_register` prompt route requires `sequences() == 1`. Loading a second sequence by default alters the qualified single-request path and needs its own performance qualification under rule 1 of the [standing orders](../../AGENTS.md).
- **Yield point.** The generation loop runs inside one V1 `run` call. Interleaving needs either a new callback through which the module asks the host for pending embedding work at a token boundary, or a module-owned queue. Either one extends the ABI.

An interleaved embedding still stalls generation for its own duration, because the GPU runs one command at a time. Decide on stage 2 with the mixed-load numbers from stage 1. The same second-sequence work serves a prompt-prefix cache and concurrent generation, so plan them together.

## Measurements on Apple M5 Pro

All open. Use OmniCoder-9B Q8_0, the pinned llama.cpp commit and an idle machine. Follow the [benchmark protocol](../../benchmarks/README.md) for schedules and the [research method](../../modules/research.md) for comparisons. Agree on each tolerance with the maintainer before running the comparison.

| Question | Method | Acceptance |
| --- | --- | --- |
| Internal correctness | Compute device tests of step 1 | Bit-identical bytes |
| Agreement with the reference | Extend the [stock adapter](../../benchmarks/adapters/llama.cpp) to enable embeddings with last-token pooling and write the raw vector for prepared input IDs. Compare with `Engine::embed` on the same IDs, before normalization, at 16, 512, 4,096 and 32,768 IDs | Proposed: cosine similarity at least 0.999 and a reported maximum absolute difference. Maintainer approval required. The prompt path uses FP16 operands and FP16 K/V, so bit equality with an FP32 reference is not expected |
| HTTP fidelity | `POST /v1/embeddings` with `float` and `base64` against the SDK vector for the same IDs | Base64 bytes identical to the normalized SDK vector. Float values round-trip to the same `f32` |
| OpenAI client | Extend [`scripts/openai_client.py`](../../scripts/openai_client.py) with `client.embeddings.create` | Unit-length vectors of 4,096 values |
| Weight duplication | `device.metal_bytes` from the module status and process footprint after load, after the first generation, and after the first embedding of the same length | No growth beyond the prompt scratch that generation allocates for that length |
| Idle cost | Generation latency and rate with the service enabled and no embedding traffic, A/B against disabled, in ABBA blocks | Difference within the study's precision criterion |
| Embedding throughput | Inputs of 16, 128, 512, 2,048 and 8,192 IDs, first and reset visits: time per input and input tokens/s through the SDK and through HTTP | Report. Compare with llama.cpp serving the same model with `--embeddings --pooling last` |
| Mixed load | A fixed generation workload with embedding requests arriving at fixed intervals: generation first-token latency, generation rate, embedding latency including queue time | Report. Input to the stage 2 decision |
| Isolation | Generation token IDs for a fixed greedy request with and without embedding requests between repetitions | Identical IDs and bytes |

## Open decisions for the maintainer

1. **Special tokens in text inputs.** llama.cpp parses special spellings such as `<|im_end|>` in embedding inputs. Parsing matches the reference for text inputs. Plain encoding treats client text as data. Recommended: parse, to match the reference, and compare engines on token-ID inputs, where the question does not arise. The plugin has both encoders: `Specials::encode(bpe, text, true)` and `compute::text::encode`.
2. **Input format per model.** Purpose-trained Qwen embedding models append the end token and accept an instruction prefix. A [model profile](selection.md) could carry an optional `embeddings` object with a prefix, a suffix and the pooling mode. Recommended: start with raw text and no added tokens, as llama.cpp does for a GGUF without `add_eos_token`.
3. **Tolerance against the reference.** See the table above.
4. **Default on.** After qualification, per step 3 of the plan.
5. **A separate `embeddings` permission.** The route uses `auth.inference` today. Add a flag only if an operator needs embeddings open and generation protected.
6. **Stage 2.** After the mixed-load measurement.
