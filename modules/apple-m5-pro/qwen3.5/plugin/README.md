# Native Qwen3.5 module

Read the [development guide](DEVELOPMENT.md) before changing this library. This crate packages the [compute library](../compute/README.md) behind the [native module boundary](../../../../module-api/README.md). The public entry point is `lwie_module_v1`. Build with `cargo build --release -p lwie-module-qwen35` from the repository root.

[The module](src/lib.rs) describes the device and available controls. [The Metal implementation](src/metal.rs) validates directories, prepares device resources, tokenizes text, applies sampling and advances the entire generation loop. The SDK supplies the profile's values on each call. Callbacks return token IDs and raw bytes so clients can preserve UTF-8 across token boundaries.

The context and prompt-processing mode apply at load. Attention, K/V sharing and matrix thresholds apply between requests. The default configuration uses automatic thresholds and FP16 prompt processing. A generic model name requires additional identity information. The module fingerprints the [GGUF header region](../../../../profiles/README.md) including tokenizer and template metadata.

For chat, the supplied profile selects the template. Both supported templates open each message with its role and close it before the next turn. The `qwen35` template accepts one optional leading system or developer instruction. The `qwen35-merged-system` template joins consecutive leading instructions with newlines. Both accept alternating user and assistant text, ending with a user message. The history includes the visible part of each previous answer.

The `validate` operation checks the template and tuning settings before allocation. The module descriptor lists threshold forms, numeric bounds and enumerated choices for clients.

## Model-local tuning

Use `prefill_width` at load to select the wide prompt block. Zero preserves automatic selection. Fixed widths are 1024, 2048 and 4096 tokens. The `chunked_reader` session setting selects `auto`, `serial` or `split`. For example, `lwie -m omnicoder --set prefill-width=2048 --set chunked-reader=split` applies both explicitly. Use an ordinary load to retain automatic decisions. [Model-aware help](../../../../cli/README.md) lists the remaining controls.

## Native measurements

A prepared SDK request with `native_timing: true` captures the start and end of the synchronous prompt submission and the cost of native reset on the host monotonic clock. For this module the Metal submission includes the final vocabulary projection and fused greedy selection. The interval ends on return from that operation, before text decoding and delivery. The [benchmark adapter](../../../../sdk/examples/benchmark.rs) measures the subsequent delivery boundary independently. Ordinary generation keeps phase timing disabled.

The optional `bench-mtp` feature supports [fixed-depth prediction trials](../../../../benchmarks/omnicoder-mtp.md#measure-four-token-proposals). The measured load takes a verified `mtp_head` path. The default empty value runs ordinary inference. The head path requires greedy decoding and the native timing request.
