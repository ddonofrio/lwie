# Native module interface

See [development](DEVELOPMENT.md) for the ABI tests. [The V1 interface](src/lib.rs) connects a host to a trusted native library. Each module implements `Module` and exports `lwie_module_v1` with `export_module!`. The host checks that symbol before creating an instance.

A call borrows a frame for its duration. Its operation is one JSON record. The optional token array travels as a pointer and count. During generation a synchronous callback receives token IDs and their exact bytes. Returning false requests cancellation. A single final reply carries a JSON result. Each allocator frees its own memory.

| Operation | Contract |
| --- | --- |
| `describe` | Hardware, architecture, identity and tunable settings |
| `probe` | Inspect a GGUF path and report compatibility before loading weights |
| `validate` | Check resolved execution settings and the template before replacing the resident model |
| `load` | Create one instance from a path and resolved settings |
| `run` | Execute a request in the module, with optional borrowed token IDs |
| `close` | Release the module-owned instance and clear the handle |

A host serializes calls to a given instance and keeps the library alive until the instance drops. A module is native code in the application's process. Install libraries from trusted sources in a dedicated location.
