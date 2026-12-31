# Evaluate embeddings from the resident model and ship the host side

The maintainer asked for an evaluation of [issue 23](https://github.com/ddonofrio/lwie/issues/23): serve embeddings on a separate port from the model that serves generation. The Mac was in use, so the work ran on Linux. No model was loaded and no inference, benchmark or device check ran. The maintainer then asked to build the parts that need no model and to document the rest for later implementers.

The [embeddings decision](../../docs/architecture/embeddings.md) records the evaluation. Reading the code at `ea92652` showed that the decode schedule already leaves the output-normalized hidden state in the workspace on every token, at the point the pinned llama.cpp commit uses for embeddings. Last-token pooling needs a prompt pass that ends before the vocabulary selection. The plugin resets the model for every request, so an embedding request between two generation requests shares no state with them. The decision lists the module plan, the two-sequence alternative with its memory and default-path costs, the device measurements and six open decisions.

This change ships the host side, version 0.2.0-alpha:

- The [module interface](../../module-api/src/lib.rs) has an `embed` operation with a default that reports the missing capability. Vectors return as little-endian `f32` bytes through the existing callback, so the V1 frame is unchanged.
- The [SDK](../../sdk/src/lib.rs) has `Engine::embed` and `normalize`, and reports the module's `embeddings` descriptor.
- The [daemon](../../daemon/src/embeddings.rs) serves `POST /v1/embeddings` with float and base64 output on the main listener and on a second listener from the [policy](../../control/src/lib.rs). The service is off by default because the Qwen3.5 module reports no embeddings yet.
- The [fixture module](../../scripts/fixture/src/lib.rs) returns synthetic vectors for the tests.

Validation on Linux: `./scripts/check` passed with Rust 1.100.1, the toolchain of the CI runners. The first push failed Clippy there on a chunk lint that Rust 1.97 lacks, and a second commit fixed it. New tests cover the interface ([embed](../../module-api/tests/embed.rs), [lifetime](../../module-api/tests/lifetime.rs)), the [SDK](../../sdk/src/tests.rs), the [policy](../../control/src/tests.rs), input shapes and base64 in the [daemon](../../daemon/src/tests.rs), and both listeners, permissions, context errors, the disabled service and an occupied port in the [service test](../../scripts/service_test.py). The service test failed before the daemon change because the policy rejected the `embeddings` field.

Open work: implement `hidden` and `embed` in the Qwen3.5 module, run the correctness, memory, throughput and mixed-load measurements on Apple M5 Pro, agree on the tolerance against llama.cpp, and then turn the service on by default. macOS CI and every device check are pending.
