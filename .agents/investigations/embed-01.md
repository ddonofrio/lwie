# EMBED-01 · Serve embeddings beside generation from one resident model

**Status.** Open · **Stage.** Prototype · **Scope.** SDK, module interface and daemon, first on Qwen3.5 on Apple M5 Pro · **Opened.** 2026-12-23

## Reason

Issue [#23](https://github.com/ddonofrio/lwie/issues/23) asks whether loading a compatible model can expose an OpenAI-compatible embeddings endpoint without a second copy of the weights.

## Explanation

The question covers which hidden state, pooling and normalization to return, how to keep embedding requests from disturbing generation state, the scheduling of one GPU between both services, and the changes needed in the V1 interface, which serializes calls to an instance. No earlier investigation of embeddings exists in the repository.

The code reading at `ea92652` predicts that the service is feasible with one copy of the weights. The decode schedule writes the output-normalized hidden state to the workspace on every token, at the point the pinned llama.cpp commit uses for embeddings. Last-token pooling is then a prompt pass that ends before the vocabulary selection. The plugin resets the model for every request, so a queued embedding request shares no state with generation. The [embeddings decision](../../docs/architecture/embeddings.md) holds the full analysis, the module plan and the measurement protocol. No measurement supports these predictions yet.

## Evidence

- Issue [#23](https://github.com/ddonofrio/lwie/issues/23) and pull request [#25](https://github.com/ddonofrio/lwie/pull/25)
- [Embeddings decision](../../docs/architecture/embeddings.md) and the [development note](../notes/2026-12-23-embeddings.md)
- [Module interface](../../module-api/README.md), [SDK](../../sdk/README.md#embeddings) and [service route](../../daemon/README.md#embeddings), tested on Linux with synthetic modules
- **Missing.** The Qwen3.5 module implementation, a numerical reference and every device measurement: correctness against llama.cpp, memory, throughput, idle cost and mixed load.

## History

- 2026-12-23 · Opened from issue #23.
- 2026-12-23 · Moved to Prototype. The host contract shipped in 0.2.0-alpha, off by default, with the analysis and plan. Read from code only; no model was loaded.

## Next step

Implement `hidden` and `embed` in the Qwen3.5 module and run the [measurements](../../docs/architecture/embeddings.md#measurements-on-apple-m5-pro) on Apple M5 Pro. Confirm only if the vectors agree with the reference within the tolerance the maintainer approves, the weights stay single and idle availability leaves generation within the study's precision. Then turn the service on by default.
