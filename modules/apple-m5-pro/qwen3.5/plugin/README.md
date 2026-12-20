# Native Qwen3.5 module

Read the [development guide](DEVELOPMENT.md) before changing this library. This crate packages the [compute library](../compute/README.md) behind the [native module boundary](../../../../module-api/README.md). The public entry point is `lwie_module_v1`. Build with `cargo build --release -p lwie-module-qwen35` from the repository root.

[The module](src/lib.rs) describes the device and available controls. [The Metal implementation](src/metal.rs) validates directories, prepares device resources, tokenizes text, applies sampling and advances the entire generation loop. The SDK supplies the profile's values on each call. Callbacks return token IDs and raw bytes so clients can preserve UTF-8 across token boundaries.

The context and prompt-processing mode apply at load. Attention, K/V sharing and matrix thresholds apply between requests. The default configuration uses automatic thresholds and FP16 prompt processing. A generic model name requires additional identity information. The module fingerprints the bounded GGUF directory including tokenizer and template metadata.
