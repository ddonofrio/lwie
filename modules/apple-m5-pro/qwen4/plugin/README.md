# Native Qwen4 module

Read the [development guide](DEVELOPMENT.md) before changing this library. This crate packages the [compute library](../compute/README.md) behind the [native module boundary](../../../../module-api/README.md). The public entry point is `lwie_module_v1`. Build it with `cargo build --release -p lwie-module-qwen4` from the repository root.

| Operation | Result |
| --- | --- |
| `describe` | Identity, hardware, architecture and the `context` option, 131,072 tokens by default |
| `probe` | Binds the model and returns `header_sha256`, `tensor_count`, the bytes of both files and the quantization |
| `validate`, `load`, `run` | `Qwen4 execution is not available in this version` |

`validate` refuses too, because the SDK calls it before it releases the resident model. The current model therefore stays loaded.

The [fingerprint](../../../../profiles/README.md) covers the header region of the first file. The [development note](../../../../.agents/notes/2026-12-24-qwen4-module-base.md) records the one of the supported file. A profile follows once its template is ready.
