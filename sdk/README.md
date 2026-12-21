# Embed LWIE in a Rust application

Start with the [chat example](examples/chat.rs). Use this route when your application owns the model and its memory. It runs in the calling process. For development, read the [SDK guide](DEVELOPMENT.md).

## First request

Build the module and the Rust example from the workspace root on the supported device. Supply the path to the [OmniCoder Q8_0 artifact](../profiles/README.md).

```sh
cargo build --release --locked --workspace
cargo run --release --locked -p lwie --example chat -- "$MODEL" "What is 4 + 5?"
```

An application can use `lwie = { path = "/path/to/lwie/sdk" }` and `serde_json = "1"` as dependencies. Put the module library beside the executable or set `LWIE_MODULE_PATH` to the installed library or a list of installation directories separated by the platform path separator.

```rust
use lwie::{Engine, Result};
use serde_json::json;

fn answer(path: &str) -> Result<String> {
    let mut engine = Engine::discover()?;
    let info = engine.inspect(path)?;
    eprintln!("{} on {}", info["model"], info["hardware"]);
    engine.load(path, &json!({}))?;
    let mut output = Vec::new();
    let request = json!({
        "messages": [{"role":"user", "content":"Name a moon of Jupiter."}],
        "overrides": {"enable_thinking": false}
    });
    engine.run(&request, &[], &mut |_, bytes| {
        output.extend_from_slice(bytes);
        true
    })?;
    engine.eject();
    String::from_utf8(output).map_err(|e| e.to_string())
}
```

## Lifetime

Use one thread per engine. `inspect` reads metadata and the tensor directory. `load` prepares weights, returning the selected [module and profile](../docs/architecture/selection.md). Repeating the same path keeps the model resident and returns `reused: true`. Replacement checks the next file, template and settings and releases the previous weights before allocating the next set. A device allocation failure leaves the engine empty. `eject` returns true when it releases a resident. Dropping the engine also releases it.

Install trusted native libraries. They run with the application's memory and permissions. `Engine::from_paths` takes an explicit set of files or directories. Call `refresh` to rescan installation directories and model profiles while the current model keeps its original settings. Eject a resident before replacing its own library on disk. A subsequent load can select the new code. A resident owns its library through the final callback and resource release.

## Settings and generation

- `info` returns settings, sources, option descriptions, hardware, device allocation at load, module version and profile identity. `export` writes this snapshot to a JSON file.
- `load(path, &json!({"context": 8192}))` selects capacity at preparation time. Use `eject` before changing a load setting on the same path.
- `set(&json!({"top_k": 32}))` updates the session atomically. `reset` restores the original load settings. The `overrides` object applies to just one request.
- `resolve(&json!({"top_k": 24}))` returns the effective configuration for a prospective request with each override marked as a request source. Each setting describes its type, scope and default. Numeric limits and module choices accompany the descriptions. With penalties enabled, keep `top_k + penalty_last_n` at or below 128.
- `run` accepts one text conversation, a raw `prompt` string or a borrowed slice of token IDs. Supply the full history for each conversation. Return `true` to continue from the token callback and `false` to cancel. Decode complete UTF-8 sequences across token boundaries. The result gives token counts, finish reason and device state.
- The [measurement example](examples/measure.rs) compares two consecutive requests against a JSON array of expected IDs. Use it with a separate JSON array of input IDs and the same GGUF used to create the reference.

## Controlling a separate process

Enable the optional `service` feature for a [local administration client](../control/README.md). The default SDK links the inference interface only.

## Logging

Use the host application’s Rust `log` subscriber. Select `info` to observe model loads and releases, or `debug` for selection and request boundaries. The application owns formatting and output.

## Measure a loaded request

The [benchmark adapter](examples/benchmark.rs) uses `Engine::from_paths` with the pinned module search path, automatic model selection and public load, generation and eject operations. Follow the [benchmark protocol](../benchmarks/README.md#native-adapters) to freeze prepared input IDs, build settings and reference outputs. The [measurement example](examples/measure.rs) also supports a direct two-visit check with a local input and reference.
