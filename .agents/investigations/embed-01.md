# EMBED-01 · Serve embeddings beside generation from one resident model

**Status.** Confirmed · **Stage.** Used by default · **Scope.** SDK, module interface and daemon, first on Qwen3.5 on Apple M5 Pro · **Opened.** 2026-12-23

## Reason

Issue [#23](https://github.com/ddonofrio/lwie/issues/23) asks whether loading a compatible model can expose an OpenAI-compatible embeddings endpoint without a second copy of the weights.

## Explanation

The question covers which hidden state, pooling and normalization to return, how to keep embedding requests from disturbing generation state, the scheduling of one GPU between both services, and the changes needed in the V1 interface, which serializes calls to an instance. No earlier investigation of embeddings exists in the repository.

The code reading at `ea92652` predicts that the service is feasible with one copy of the weights. The decode schedule writes the output-normalized hidden state to the workspace on every token, at the point the pinned llama.cpp commit uses for embeddings. Last-token pooling is then a prompt pass that ends before the vocabulary selection. The plugin resets the model for every request, so a queued embedding request shares no state with generation. The [embeddings decision](../../docs/architecture/embeddings.md) holds the full analysis, the module plan and the measurement protocol. The Qwen3.5 module implements that design. The [results](../../docs/architecture/embeddings.md#results) at `ee2c427` support the predictions: the lowest cosine similarity against llama.cpp was 0.9999973, the weights stayed single, idle availability showed no cost and generation kept its text.

## Evidence

- Issue [#23](https://github.com/ddonofrio/lwie/issues/23) and pull request [#25](https://github.com/ddonofrio/lwie/pull/25)
- [Embeddings decision](../../docs/architecture/embeddings.md) and the [development note](../notes/2026-12-23-embeddings.md)
- [Module interface](../../module-api/README.md), [SDK](../../sdk/README.md#embeddings) and [service route](../../daemon/README.md#embeddings), tested on Linux with synthetic modules
- Qwen3.5 module: [`hidden`](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs), its [device checks](../../modules/apple-m5-pro/qwen3.5/compute/src/hidden_check.rs), [`embed`](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs) and the [development note](../notes/2026-12-23-qwen-embeddings.md)
- Measurement tools: [SDK example](../../sdk/examples/embeddings.rs) and [service comparison](../../benchmarks/embeddings.py)
- Raw data: `.build/embeddings-evidence` on the measuring machine
- **Missing.** The process footprint.

## History

- 2026-12-23 · Opened from issue #23.
- 2026-12-23 · Moved to Prototype. The host contract shipped in 0.2.0-alpha, off by default, with the analysis and plan. Read from code only; no model was loaded.
- 2026-12-23 · Implemented in the Qwen3.5 module, with the device checks and measurement tools. The stage stays Prototype: no model was loaded.
- 2026-12-23 · The maintainer approved a cosine similarity of at least 0.999 against llama.cpp, before any test.
- 2026-12-23 · Moved to Device test. Every measurement ran at `ee2c427` and passed, so the service is on by default. LWIE was slower than llama.cpp up to 512 IDs and faster from 2,048, which opened [PREFILL-06](prefill-06.md).
- 2026-12-23 · With the prediction head loaded and the short routes, the cosine similarity against llama.cpp stayed at 0.999997 or more in a run of eight sizes and one of seven. LWIE is now slower only up to 256 IDs.
- 2026-12-23 · Confirmed at `a0ad3c1`: the three device checks pass, one of them with drafts between embeddings, and generation equals `main`.

## Next step

None is required. Reopen it if waiting behind a running generation becomes a problem in use: [stage 2](../../docs/architecture/embeddings.md#scheduling-and-isolation) describes a second sequence.
