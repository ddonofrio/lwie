# Qwen4-35B-A3B on Apple M5 Pro

See the [development guide](DEVELOPMENT.md) for tests and open checks. [Issue #41](https://github.com/ddonofrio/lwie/issues/41) holds the goal, the verified facts and the order of the work.

This module is in development and refuses to load a model. It reads the directory of the supported file, checks every tensor and reports a mismatch by name. The supported file is Unsloth's `UD-IQ4_XS` export in two GGUF parts, 912 tensors in total.

- [Compute library](compute/README.md) · Reader, binder and scalar decoders
- [Splash decode profile](splash-profile.md) · Where the reference engine spends a cycle, protocol ready and results pending
- [Native module](plugin/README.md) · Entry point for the SDK
