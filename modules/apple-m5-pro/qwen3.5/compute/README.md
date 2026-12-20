# Qwen3.5 compute library

See [development](DEVELOPMENT.md) for the local test matrix. This private Rust package owns the device computation.

- [GGUF](src/gguf.rs) bounds metadata and tensor offsets. [The binder](src/qwen35.rs) checks every tensor against the text architecture.
- [Model bindings](src/model_bindings.rs) turn a validated directory into upload ranges and a reusable workspace. [The session](src/native_model.rs) holds the device, command queue, weights, caches and recurrent state.
- [Prefill](src/native_hybrid.rs) processes blocks of prompt tokens. [Decode](src/forward.rs) advances the sequence. [The Metal bridge](src/native_encoder.m) encodes the module's kernels on the device.
- [Sampling](src/sample.rs) and [chat encoding](src/chat.rs) implement operations used with a resolved profile. The [fixtures](tests/fixtures/qwen35.rs) let contributors exercise the contract with synthetic directories.

The feature set in the [manifest](Cargo.toml) compiles tiled and split feed-forward weights, FP16 K/V storage, matrix attention, prepared recurrent gates, FP16 prompt operations and exact vocabulary selection. Runtime selection depends on the request shape.

The native model owns its wide prompt block selection and chunked reader. Its setters retain the same automatic width and reader selection for the default configuration. The [module controls](../plugin/README.md#model-local-tuning) provide explicit choices to each instance.

The optional [four-draft measurement loop](src/fixed_mtp.rs) uses the existing verification and rollback primitives. The [prediction protocol](../../../../benchmarks/omnicoder-mtp.md#measure-four-token-proposals) specifies how it receives weights and accounts for proposals.
