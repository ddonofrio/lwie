# Keep the faster short routes for embeddings only

The [short prompt routes](2026-12-23-short-prompts.md) and the [FP16 blocks from 33 tokens](2026-12-23-fp16-short-prompts.md) served generation and embeddings alike. Comparing 1,024 output tokens with `main` showed that they change some answers: 4 of 16 requests with FP16 operands, and 1 of 16 without them. The earlier comparison stopped at 256 tokens and missed it.

The [output rule](2026-12-23-splash-output-rule.md) asks generation for equal tokens. Embeddings have an approved tolerance, a cosine similarity of at least 0.999. The routes now follow that division.

- Generation runs prompts of 2 to 16 IDs in exact passes, which equal the plain steps it ran before. Longer prompts keep the blocks of `main`: [`Plan::one_tail`](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs) is off for them and FP16 operands begin at 257 IDs.
- Embeddings take the passes to 32 IDs, FP16 operands from 33 and one padded tail.

The device checks compare the vectors of `hidden` with the state of a generation prompt: equal bits to 16 IDs, the tolerance above. The compute crate is type-checked for arm64 macOS in five feature sets. On the Mac at `a0ad3c1`, the 11 device checks pass and 28 of 28 requests equal `main` over up to 1,024 output tokens. [PREFILL-06](../investigations/prefill-06.md) holds the measurements.
