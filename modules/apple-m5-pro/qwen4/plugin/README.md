# Native Qwen4 module

Read the [development guide](DEVELOPMENT.md) before changing this library. This crate packages the [compute library](../compute/README.md) behind the [native module boundary](../../../../module-api/README.md). The public entry point is `lwie_module_v1`. Build it with `cargo build --release -p lwie-module-qwen4` from the repository root.

| Operation | Result |
| --- | --- |
| `describe` | Identity, hardware, architecture and the load settings below |
| `probe` | Binds the model and returns `header_sha256`, `tensor_count`, the bytes of both files and the quantization |
| `validate` | Checks the settings |
| `load` | Plans the memory, reads the dense weights into device memory and returns the plan |
| `run` | `Qwen4 execution is not available in this version` |

| Load setting | Default | Meaning |
| --- | --- | --- |
| `context` | 131072 | Tokens that the context can reach |
| `memory_ceiling` | 20030000000 | Bytes that the process stays under |
| `image_reserve` | 901939200 | Bytes left empty for an image model |
| `draft` | `auto` | `auto`, `off` or a folder. No draft loads yet. The plan keeps its room unless the setting is `off` |

SDK `info` reports the plan in `device.plan`: the bytes of each part, the size of an extent of keys and values, and the expert slots at an empty and at a full context. [The compute guide](../compute/README.md#memory-plan) explains the parts.

The [fingerprint](../../../../profiles/README.md) covers the header region of the first file. The [development note](../../../../.agents/notes/2026-12-24-qwen4-module-base.md) records the one of the supported file. A profile follows once its template is ready.
