# Developing the Qwen4 entry point

Follow [the module guide](../DEVELOPMENT.md). Run `cargo test -p lwie-module-qwen4` from the root. [The tests](tests/module.rs) call the exported entry with the synthetic model of the [compute library](../compute/tests/fixtures/qwen4.rs).

`probe` runs on macOS and Linux. The SDK compares the `hardware` value with the device before it probes a file.
