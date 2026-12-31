# Return embeddings from the Qwen3.5 module

The maintainer asked to carry out what remained of [issue 23](https://github.com/ddonofrio/lwie/issues/23): the Qwen3.5 half of the [embeddings decision](../../docs/architecture/embeddings.md). The [previous change](2026-12-23-embeddings.md) shipped the host side and a plan. The investigation is [EMBED-01](../investigations/embed-01.md).

The plan was checked against the code at `930c5bf` and held, with three changes:

- `hidden` and `greedy` share one function instead of a second parameter on `consume`, so `consume` keeps its signature for its other callers.
- `hidden` records its IDs in the sampler history. The plan skipped that call. Keeping it preserves the rule that the history equals the IDs the session holds.
- Agreement with llama.cpp is measured against the stock server over HTTP. That server already pools the last token and applies the same normalization, so the stock C++ adapter needs no extension.

The [plugin](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs) reports 4,096 dimensions with last-token pooling and checks every input before the first device call. Five of the six open decisions were settled from the repository's rules, and the decision record lists each reason. The tolerance against the reference stays with the maintainer.

This change is version 0.4.0-alpha. It also adds the [device checks](../../modules/apple-m5-pro/qwen3.5/compute/src/hidden_check.rs), an [SDK example](../../sdk/examples/embeddings.rs), a [service comparison](../../benchmarks/embeddings.py) with [tests](../../benchmarks/tests/test_embeddings.py) and an embeddings call in the [OpenAI client check](../../scripts/openai_client.py).

Validation on Linux: `./scripts/check` passed. The compute crate and the plugin type-check for `aarch64-apple-darwin`, with and without `bench-mtp`, and the plugin passes Clippy for that target. The SDK example, both modes of the comparison and the OpenAI client ran against the synthetic fixture module.

Open work: every check on Apple M5 Pro. No model was loaded, so correctness, memory, speed and the effect on generation are unverified. The service stays off by default until those results land.
