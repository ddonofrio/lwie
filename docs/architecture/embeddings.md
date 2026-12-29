# Embeddings from the resident model

> **Speeds on this page are provisional.** [Why](../../benchmarks/results/README.md#speed-is-being-measured-again)

**Decision.** LWIE serves embeddings from the weights that already serve generation. A module pools one vector per input inside its own execution path. The host carries the vectors to OpenAI-compatible clients on a second listener. One model, one process and one copy of the weights serve both.

This record answers [issue 23](https://github.com/ddonofrio/lwie/issues/23). The investigation journal tracks it as [EMBED-01](../../.agents/investigations/embed-01.md). It has three parts: the host contract that shipped in 0.2.0-alpha, the Qwen3.5 module on Apple M5 Pro that follows in 0.4.0-alpha, and the [measurements](#results) on that machine. The findings below are readings of the code, first at `ea92652` and again at `930c5bf` before the module was written. The results name the commit they ran at.

| Part | State |
| --- | --- |
| `embed` operation in the [module interface](../../module-api/README.md) | Shipped, tested on Linux with synthetic modules |
| `Engine::embed` and `normalize` in the [SDK](../../sdk/README.md#embeddings) | Shipped, tested on Linux |
| `POST /v1/embeddings` and the second listener in the [daemon](../../daemon/README.md#embeddings) | Shipped, on by default from 0.4.0-alpha |
| Embeddings in the [Qwen3.5 module](#the-qwen35-module) | Implemented in 0.4.0-alpha. Device checks passed |
| Correctness, memory and speed on Apple M5 Pro | [Measured](#results) at `ee2c427`, and again with the [short input routes](#short-inputs) |
| Turning the service on by default | Done in 0.4.0-alpha |

## Findings

### The hidden state is already there

The decode schedule ends every token with the output normalization. In [`encode_hidden`](../../modules/apple-m5-pro/qwen3.5/compute/src/forward.rs), the last layer's fused [residual and RMS kernel](../../modules/apple-m5-pro/qwen3.5/compute/src/residual_rms.metal) uses `bindings.output_norm` and writes 4,096 FP32 values to `workspace.ffn().normalized`. The [workspace](../../modules/apple-m5-pro/qwen3.5/compute/src/decode_workspace.rs) gives the output head the same range as `output().normalized`. The vocabulary projection reads that vector and nothing else.

The reference engine takes its embeddings from the same point. At the pinned llama.cpp commit `7b923e60af99239b876f33c192b736623ab573cf`, `src/models/qwen35.cpp` applies `output_norm`, names the result `result_norm` and assigns it to `res->t_embd` before the output head. Pooling then selects rows of that tensor in `llm_graph_context::build_pooling`.

So the embedding of a text with last-token pooling is the content of `normalized` after the final input token. The module computes it on every generation request today and discards it after the vocabulary selection. The MTP head already copies this row with [`encode_keep`](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs), which confirms that the range is stable at the end of a step.

### Last-token pooling costs a prompt pass without the vocabulary selection

The [prompt planner](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs) always leaves the final input ID to the token path (`encode_with_width` retains at least the last ID). In [`consume`](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) and in the hybrid [`execute`](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs), that final position runs `encode_greedy`, which is `encode_token` followed by the vocabulary selection. An embedding request runs `encode_token` alone for the final position and reads 16,384 bytes from shared memory.

Earlier positions need no change. Without an MTP head a block stops its last layer at the K/V write (`complete = head.is_some()` in `Workspace::encode`), and the fast prompt routes stay eligible (`share`, `direct_half_activation`, `single_register` and `recurrent_inputs` all require `head.is_none()`). The prompt work of an embedding request therefore equals the prompt work of a generation request with the same IDs. Expected cost per input: one reset, one prompt pass, no vocabulary selection.

### Mean pooling needs new device work and is slower

Mean pooling needs the final normalized state of every position. A block produces those rows only when its last layer completes, which today happens only for an MTP head (`HeadFeed`). That mode turns off the four fast routes listed above and adds the last layer's attention and feed-forward work for every position. It also needs a new kernel that accumulates the rows of the `norm` plane, plus the same accumulation for the serial tail. The module provides last-token pooling. Mean pooling is a separate, measured change.

### Request state is already isolated

The [plugin](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs) resets the model before every request after the first (`if self.used { self.model.reset()? }`). The daemon [worker](../../daemon/src/worker.rs) runs one job at a time on the engine thread. An embedding request that resets, runs its prompt and returns leaves nothing that the next generation request can read: `reset` zeroes the recurrent state and convolution history, and every active K/V slot is written before it is read. Generation holds no state across requests today, so an embedding request between two generation requests changes neither.

This holds only while each generation request starts from a reset. A future prompt-prefix cache would hold state between requests, and an embedding request on the same sequence would evict it. That change needs the second sequence described under [scheduling](#scheduling-and-isolation).

### The weights stay single

The embedding path uses the resident `NativeModel`: its buffers, pipelines and queue. It allocates no weight buffer. Its only allocations are the prompt scratch that generation prompts also use (`allocate_blocked_prefill`, FP16 staging) and a 16 KiB host vector per input. Idle availability costs one listener socket and no GPU work.

### A generative checkpoint gives weak semantic vectors

Extraction is not training. OmniCoder-9B and Qwen3.5-9B learned to predict the next token. Their last hidden state encodes that prediction, not sentence similarity. Purpose-trained models such as Qwen3-Embedding start from the same family of decoders and then train contrastively, with an instruction format and the end token as the pooled position ([Qwen3 Embedding paper](https://arxiv.org/abs/2506.05176)). Vectors from an untuned decoder tend to sit close together, so cosine scores between unrelated texts stay high and ranking quality is lower.

The service is useful where the same model's own representation is wanted, or where a client needs any embedding without loading a second model. Document it as extraction. Measure retrieval or similarity quality separately before recommending it over a purpose-trained model.

## Reference behavior

Read from llama.cpp at the pinned commit. The service matches these points unless noted.

| Topic | llama.cpp server | LWIE |
| --- | --- | --- |
| Source vector | `result_norm`, after the output normalization | Module's choice; Qwen3.5 uses the same point |
| Pooling | From GGUF metadata or `--pooling`. A model without metadata resolves to `none`, and `/v1/embeddings` rejects `none` | Module reports its modes. Qwen3.5: `last` |
| Normalization | `embd_normalize` 2 by default: divide by the Euclidean norm, accumulated in `double`. Zero stays zero | Same arithmetic in `lwie::normalize`. Always applied on the HTTP route |
| Tokenization | `add_special` and `parse_special` both true | Module's choice; Qwen3.5 parses special spellings and adds no token |
| Input shapes | String, list of strings, list of token IDs, list of token ID lists | Same |
| `encoding_format` | `float` or `base64` of the native 32-bit values | Same, little-endian |
| Response | `object`, `data[].embedding`, `index`, `model`, `usage.prompt_tokens`, `usage.total_tokens` | Same |
| Availability | `--embeddings` restricts the server to the embedding use case | Generation and embeddings stay available together |
| Chunking | Last-token pooling can split a prompt across batches | One prompt pass per input |

The OpenAI Python client sends `encoding_format: "base64"` when the caller names none, so base64 is the common path. The module returns raw `f32` bytes through the existing token callback, and the daemon encodes those bytes directly. A vector reaches a base64 client without a decimal round trip.

## The contract in 0.2.0-alpha

**Module interface.** `describe` may list `"embeddings": {"dimensions": N, "pooling": ["last"]}`. The [`embed` operation](../../module-api/src/lib.rs) takes texts in `input`, or token inputs concatenated in the borrowed ID array with their sizes in `lengths`, plus the module's session settings in `module`. The module calls `Emit::vector(index, values)` once per input, in order, with unnormalized values. Their number is `dimensions`, which the SDK checks. A false return cancels the remaining inputs. The final reply carries `prompt_tokens`, `dimensions` and `pooling`. The V1 frame is unchanged: vectors travel as bytes through the callback that carries token bytes during generation. `Module::embed` has a default body that refuses with `EMBEDDINGS_UNSUPPORTED`, so existing modules compile unchanged.

**SDK.** `Engine::embed(&request, &ids, &mut sink)` checks that the resident configuration lists `embeddings`, sends the session settings and forwards each vector as `&[f32]`. `Engine::info` exposes the module's `embeddings` descriptor. `lwie::normalize` scales to unit length.

**Daemon.** The [policy](../../control/src/lib.rs) has `embeddings.enabled` (default true) and `embeddings.listen` (default `127.0.0.1:8081`). When enabled, the daemon binds the second listener at startup and serves [`POST /v1/embeddings`](../../daemon/src/embeddings.rs) on both listeners. The second listener also serves `/health` and the model routes, and lists a model only if its module provides embeddings. An embedding request is one job in the existing queue, with the `inference` permission. The worker normalizes each vector, rejects non-finite values and checks the count.

Decisions taken in this contract, each cheap to change:

- **Listener lifetime.** The listener opens at daemon start and stays open across load, replacement and eject. Without a capable resident model the route returns 404 and the catalog is empty, as the main listener does. This gives one place and time for a port conflict and keeps the address in `lwie status` from the start. The alternative binds on load and closes on eject; clients then see a refused connection between models, and a conflict appears in the middle of a load.
- **Port conflict.** Generation owns the service. If the embeddings address is unavailable, the daemon logs the reason, reports it in the status and keeps the route on the main address.
- **Both listeners serve the route.** A client with one base URL works, and a client configured the llama.cpp way with a second URL works.
- **Unsupported model.** The route returns HTTP 400 with the module's message. The embeddings catalog lists nothing.
- **`dimensions`.** Accepted only when equal to the model's size. Truncation has no trained meaning for these vectors.
- **On by default.** The [results](#results) met the approved tolerance and showed no idle cost. A main address that takes port 8081 keeps working: the daemon reports the conflict and serves the route there.

## The Qwen3.5 module

### Compute: the final hidden state

[`NativeModel::hidden`](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) and `greedy` share one function, `advance`, that checks the IDs, selects the prompt route and runs the device work. A flag states whether the last position ends with the vocabulary selection. `greedy` sets it and reads the selected ID. `hidden` clears it and reads the 4,096 values of `normalized`. The prompt therefore takes the same serial, blocked or hybrid route for both, with the same allocations.

`hidden` records its IDs in the sampler's history, as `greedy` does, so the history always equals the IDs the session holds and generation can continue from that point. The step profile (`LWIE_STEP_PROFILE`) stays on the generation path.

The [device checks](../../modules/apple-m5-pro/qwen3.5/compute/src/hidden_check.rs) compare `hidden` with the vector that `greedy` leaves, for prompts of 1 to 4,097 IDs. Up to 16 IDs they require equal bits. Above that they require a cosine similarity of at least 0.999, because `hidden` takes the [short input routes](#short-inputs). The sizes cross every route limit and the wide block widths. They also check a repeated visit, equal Metal allocation, and equal generated IDs before and after each embedding.

#### Short inputs

An embedding prompt takes the fastest [measured route](../../.agents/investigations/prefill-06.md) for its length: exact passes up to 32 IDs, FP16 operands from 33, and one padded block for the rest of any longer prompt. The last two round differently from the blocks of a generation prompt. That is within the approved tolerance of embeddings, but it changed some generated tokens in long answers. Generation therefore keeps its own blocks and shares only the passes of 2 to 16 IDs, which equal plain steps bit for bit.

### Plugin: the `embed` operation

The [plugin](../../modules/apple-m5-pro/qwen3.5/plugin/src/lib.rs) reports 4,096 dimensions and `last` pooling. [The request reader](../../modules/apple-m5-pro/qwen3.5/plugin/src/embeddings.rs) splits the inputs and runs on every platform. [`State::embed`](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs) then

1. tokenizes every text and checks every size against the context, so a request with one long input fails before any device work,
2. turns the sampler off, because an active sampler disables two fast prompt routes, and applies the session controls that generation applies. Generation sets its own sampler on every request,
3. resets, runs `hidden` and emits the vector for each input, and stops when the callback returns false.

A loaded [prediction head](../../modules/apple-m5-pro/qwen3.5/plugin/README.md#multi-token-prediction) takes no part in an embedding. The head starts over after the next generation prompt. A [device check](../../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#check-the-hidden-state-for-embeddings) alternates embeddings and drafted generations and passes.

## Scheduling and isolation

**Stage 1, in this contract: one queue.** Embedding and generation jobs share the worker's queue of 16. Both sockets accept requests at any time. Execution is serial on the engine thread, in arrival order. An embedding request behind a generation waits for that generation to finish. A generation behind a batch of embeddings waits for the batch. With the measured rates of the [v0.0.1 study](../../benchmarks/results/omnicoder-m5-pro-v2/README.md) (about 850 input tokens/s at 110K and about 88 generated tokens/s at 10K), a 1,024-token answer occupies the worker for roughly 12 s after its prompt, and that is the longest wait a default generation adds to an embedding. These figures come from generation runs. The [mixed load](#results) measured the wait.

This stage needs no change to scheduling or the ABI, adds no memory and cannot affect generation when no embedding request arrives.

**Cancellation.** A disconnected embeddings client cancels between inputs, when the worker sees the closed reply channel in the vector callback. One input is one Metal command and runs to completion, as a generation prompt does today.

**Context.** Each input may use the full loaded context. The limit is per input.

**Scratch reuse.** The prompt scratch holds one wide block width at a time. An automatic load uses a width of 1,024 for prompts of 1,025 to 2,048 IDs and 2,048 above that. Shorter prompts keep the current scratch. An embedding of 1,025 to 2,048 IDs between two longer prompts makes the next long prompt allocate its scratch again, as a generation request of that length does today. The mixed-load measurement shows the cost.

**Stage 2, only if measurements justify it: interleave at token boundaries.** To let a short embedding request run during a long generation, the module needs a second sequence with its own recurrent state and K/V, and the generation loop needs a point where it yields. Three facts from the code set the cost:

- **Memory.** [`DecodeWorkspace::with_sequences`](../../modules/apple-m5-pro/qwen3.5/compute/src/decode_workspace.rs) gives every sequence the same capacity. One sequence holds 8 attention layers × 2 caches × capacity × 2,048 bytes of FP16 K/V, plus about 52.7 MB of recurrent state. At the default context of 102,400 that is 3.36 GB of K/V for a second sequence. A usable design needs a capacity per sequence, for example 8,192 positions (268 MB) for the embeddings lane.
- **Generation defaults.** A session with two sequences changes generation today: `PairOptions::for_session(2)` enables the paired options, and the `single_register` prompt route requires `sequences() == 1`. Loading a second sequence by default alters the qualified single-request path and needs its own performance qualification under rule 1 of the [standing orders](../../AGENTS.md).
- **Yield point.** The generation loop runs inside one V1 `run` call. Interleaving needs either a new callback through which the module asks the host for pending embedding work at a token boundary, or a module-owned queue. Either one extends the ABI.

An interleaved embedding still stalls generation for its own duration, because the GPU runs one command at a time. Decide on stage 2 with the mixed-load numbers from stage 1. The same second-sequence work serves a prompt-prefix cache and concurrent generation, so plan them together.

## Measurements on Apple M5 Pro

The protocol, fixed before the runs. Use OmniCoder-9B Q8_0, the pinned llama.cpp commit and an idle machine. Follow the [research method](../../modules/research.md) for comparisons. Agree on each tolerance with the maintainer before running the comparison. The [embedding measurement guide](../../benchmarks/README.md#embedding-measurements) has the commands.

| Question | Method | Acceptance |
| --- | --- | --- |
| Internal correctness | Compute device tests of step 1 | Bit-identical bytes up to 16 IDs, cosine similarity at least 0.999 with the generation route above |
| Agreement with the reference | `benchmarks/embeddings.py agree` against stock `llama-server --embeddings --pooling last` with the same input IDs, at 16, 512, 4,096 and 32,768 IDs. Both services apply the same normalization | Cosine similarity at least 0.999 and a reported maximum absolute difference, approved by the maintainer on 2026-12-23 before the test. The prompt path uses FP16 operands and FP16 K/V, so bit equality with an FP32 reference is not expected |
| HTTP fidelity | `POST /v1/embeddings` with `float` and `base64` against the vector of the [SDK example](../../sdk/examples/embeddings.rs) for the same IDs | Base64 bytes identical to the normalized SDK vector. Float values round-trip to the same `f32` |
| OpenAI client | [`scripts/openai_client.py`](../../scripts/openai_client.py) calls `client.embeddings.create` against the fixture. Repeat the call against the loaded model | Unit-length vectors of 4,096 values |
| Weight duplication | `device.metal_bytes` from the module status and process footprint after load, after the first generation, and after the first embedding of the same length | No growth beyond the prompt scratch that generation allocates for that length |
| Idle cost | Generation latency and rate with the service enabled and no embedding traffic, A/B against disabled, in ABBA blocks | Difference within the study's precision criterion |
| Embedding throughput | Inputs of 16, 128, 512, 2,048 and 8,192 IDs, first and reset visits: time per input and input tokens/s through the SDK and through HTTP | Report. Compare with llama.cpp serving the same model with `--embeddings --pooling last` |
| Mixed load | A fixed generation workload with embedding requests arriving at fixed intervals: generation first-token latency, generation rate, embedding latency including queue time | Report. Input to the stage 2 decision |
| Isolation | Generation token IDs for a fixed greedy request with and without embedding requests between repetitions | Identical IDs and bytes |

### Results

Mac mini, Apple M5 Pro, 24 GB, OmniCoder-9B Q8_0, commit `ee2c427`, 23 December 2026. The inputs were real token IDs of Rust code. LWIE ran seven visits per size and llama.cpp five.

**Agreement and speed.** Every size passed the approved cosine similarity of 0.999.

| Input IDs | LWIE SDK, median ms (range) | llama.cpp, median ms (range) | Cosine similarity | Maximum difference |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 444 (438 to 446) | 52 (52 to 77) | 0.999999999 | 9.7e-6 |
| 128 | 518 (517 to 520) | 135 (134 to 139) | 0.9999996 | 5.4e-5 |
| 512 | 595 (591 to 597) | 469 (467 to 469) | 0.9999993 | 1.7e-4 |
| 2,048 | 1,880 (1,829 to 1,903) | 2,001 (1,992 to 2,036) | 0.9999993 | 1.0e-4 |
| 4,096 | 3,484 (3,412 to 3,490) | 4,158 (4,150 to 4,251) | 0.9999973 | 1.4e-4 |
| 8,192 | 6,437 (6,302 to 6,476) | 9,005 (8,860 to 9,046) | 0.9999995 | 9.0e-5 |
| 10,000 | 7,433 (7,406 to 7,485) | 11,263 (11,188 to 11,570) | 0.9999991 | 8.3e-5 |
| 32,768 | 26,208 (26,081 to 26,255) | 42,557 (42,187 to 43,720) | 0.9999985 | 1.4e-4 |

The speed comparison is indicative. LWIE ran through the SDK and llama.cpp over HTTP with little free memory. The largest size used a physical batch of 16,384 and a context of 33,024 in llama.cpp, because a batch of 32,768 didn't answer within eight minutes. LWIE is slower on short inputs.

**With the short input routes.** Measured at `31b17eb` with the prediction head loaded, except 128 and 512 IDs, measured at `d4cbd93`. Every size kept a cosine similarity of at least 0.999997. One visit per size for 128 and 512.

| Input IDs | LWIE SDK, median ms | llama.cpp, median ms |
| ---: | ---: | ---: |
| 16 | 78 | 52 |
| 128 | 204 to 206 | 134 |
| 512 | 438 | 459 |
| 2,048 | 1,463 | 1,940 |
| 4,096 | 2,766 | 4,021 |
| 8,192 | 5,470 | 8,582 |
| 10,000 | 6,923 | 10,779 |
| 32,768 | 24,158 | 41,478 |

At `a0ad3c1`, the final revision, 24, 300, 301 and 2,900 IDs gave at least 0.9999983, with a maximum difference of 3.8e-4. Generation equalled `main` in 28 of 28 requests of up to 1,024 output tokens.

The remaining results are from `ee2c427`.

- **Internal correctness.** Both device checks passed bit for bit.
- **HTTP.** The vectors equal the SDK's at all eight sizes, with medians of 439, 517, 590, 1,726, 3,186, 6,417, 7,614 and 26,311 ms. The OpenAI client 3.76.1 received two unit vectors of 4,096 values.
- **Memory.** `metal_bytes` was equal for an embedding and a generation of the same length, 11.01 to 11.37 GB by size. The process footprint was not recorded.
- **Isolation.** The generated text was identical in every comparison.
- **Idle cost.** Eight processes in ABBA and BAAB order, 12 requests per group. First text took 7,839 ms (7,641 to 8,107) with the service on and 7,799 ms (7,666 to 8,194) with it off. Generation took 8,233 ms (8,116 to 8,255) and 8,226 ms (8,182 to 8,239). The differences are below the spread between processes.
- **Mixed load.** Eight generations of 512 IDs after a 10,000-ID prompt, four of them with one 512-ID embedding per second. Generation after the first text took 16,467 to 16,582 ms with embeddings and 16,427 to 16,501 ms without. Served embeddings took 17.5 to 24.2 s, against 0.59 s alone. In each loaded generation 16 were served and 7 or 8 received HTTP 429 because the queue was full.

The raw data stays on the measuring machine in `.build/embeddings-evidence`.

## Decisions

Settled on 2026-12-23, the first five from the repository's own rules:

1. **Special tokens in text inputs.** Parse them. The [module criteria](../../modules/DEVELOPMENT.md) require agreement with an independent reference, and llama.cpp parses special spellings in embedding inputs. An embedding input has no conversation roles that a spelling could forge.
2. **Input format per model.** Raw text with no added tokens, as llama.cpp does for a GGUF without `add_eos_token`. A model profile gains an embedding format when a purpose-trained model needs one.
3. **Default on.** Done, with the results above. The [first standing order](../../AGENTS.md) admits a default only with device evidence.
4. **A separate `embeddings` permission.** Keep `auth.inference`. The [project workflow](../../DEVELOPMENT.md) asks for the smallest useful change, and no operator needs the split today.
5. **Stage 2.** Not part of this change. The mixed load shows the cost of one queue: embeddings wait for the whole generation, and generation keeps its speed.
6. **Tolerance against the reference.** Cosine similarity of at least 0.999. The maintainer approved it before any test, as the module criteria require.
