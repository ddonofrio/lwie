# EMBED-01 · Serve embeddings beside generation from one resident model

**Status.** Open · **Stage.** Analysis · **Scope.** SDK, module interface and daemon, first on Qwen3.5 on Apple M5 Pro · **Opened.** 2026-12-23

## Reason

Issue [#23](https://github.com/ddonofrio/lwie/issues/23) asks whether loading a compatible model can expose an OpenAI-compatible embeddings endpoint without a second copy of the weights.

## Explanation

The question covers which hidden state, pooling and normalization to return, how to keep embedding requests from disturbing generation state, the scheduling of one GPU between both services, and the changes needed in the V1 interface, which serializes calls to an instance. No earlier investigation of embeddings exists in the repository.

## Evidence

- Issue [#23](https://github.com/ddonofrio/lwie/issues/23)
- [Module interface](../../module-api/README.md) and [service lifetime](../../daemon/README.md#lifetime-and-capacity)
- **Missing.** A numerical reference and every measurement.

## History

- 2026-12-23 · Opened from issue #23.

## Next step

Follow issue #23.
