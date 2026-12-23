# Resume prompts without a copy of the prediction head

The first version of [prefix reuse](2026-12-23-prefix-reuse.md) also resumed prompts that fed the prediction head block by block. It copied the head's pending row and kept a separate block schedule for it. The change for issue [#27](https://github.com/ddonofrio/lwie/issues/27) serves the head in its empty mode at every prompt length. There the head takes only the last position's hidden state, which a resumed prompt computes itself.

The support for a fed head was removed, and a prompt has one schedule with or without the head. The plugin starts a request with `begin` and `prompt` from [the session](../../modules/apple-m5-pro/qwen3.5/compute/src/native_prefix.rs) and lets the head `follow`. A session with a head accepts the legacy attention reader only at its first position, so that setting processes whole prompts. Room for the copies now counts all memory on the device, the head included.

Validation on Linux: `./scripts/check`, the compute unit tests that build there, and type checks for `aarch64-apple-darwin`. No Metal code ran. The device check covers resumed prompts followed by the head.
