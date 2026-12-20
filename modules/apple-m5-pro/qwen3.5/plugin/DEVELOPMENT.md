# Developing the Qwen3.5 entry point

Follow [the module guide](../DEVELOPMENT.md). Run `cargo test -p lwie-module-qwen35` from the root, then verify the release library through the SDK. Keep one synchronous request inside the library from prefill to completion. The session owns all model state. Validate settings and token budgets before starting work on the device.
