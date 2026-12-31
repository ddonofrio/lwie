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
use lwie::Engine;
use serde_json::json;
use std::error::Error;

fn answer(path: &str) -> Result<String, Box<dyn Error>> {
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
    Ok(String::from_utf8(output)?)
}
```

## Lifetime

Use one thread per engine. `inspect` reads metadata and the tensor directory and reports the settings, also those of a file that a load would refuse. `load` prepares weights, returning the selected [module and profile](../docs/architecture/selection.md). Repeating the same path keeps the model resident and returns `reused: true`. Replacement checks the next file, its template, its settings, the files that they name and its memory, and then releases the previous weights before allocating the next set. A device allocation failure leaves the engine empty. `eject` returns true when it releases a resident. Dropping the engine also releases it.

Install trusted native libraries. They run with the application's memory and permissions. `Engine::from_paths` takes an explicit set of files or directories. Call `refresh` to rescan installation directories and model profiles while the current model keeps its original settings. Eject a resident before replacing its own library on disk. A subsequent load can select the new code. A resident owns its library through the final callback and resource release.

## Settings and generation

- `info` returns settings, sources, option descriptions, hardware, device allocation at load, module version and profile identity. `export` writes this snapshot to a JSON file.
- `load(path, &json!({"context": 8192}))` selects capacity at preparation time. Use `eject` before changing a load setting on the same path.
- `set(&json!({"top_k": 32}))` updates the session atomically. `reset` restores the original load settings. The `overrides` object applies to just one request.
- `resolve(&json!({"top_k": 24}))` returns the effective configuration for a prospective request with each override marked as a request source. Each setting describes its type, scope and default. Module choices accompany the descriptions, and numeric limits do in the [fields of a domain](../module-api/README.md): what they admit is what a check accepts. With penalties enabled, keep `top_k + penalty_last_n` at or below 128. A module with the feature `any-top-k` takes any `top_k`, with 0 or -1 for the whole vocabulary. With the feature `text-penalties` the penalties count the whole text, go from -2 to 2 and above 0 for `repeat_penalty`, and there is no `penalty_last_n`. `seed: -1`, or null, draws a new one for each request, also when `load` or `set` gives it: `info`, `export` and `resolve` then show null, and the result of `run` has the `seed` that it used. Only a generation draws.
- Every operation returns `lwie::Result`. Its error is a `Fault` with a `message` and a `kind`: `Invalid` for a request, a setting or a file that the application can correct, `Context` for a prompt longer than the context, and `Internal` for a failure of the module, the device or the system.
- `run` accepts one text conversation, a raw `prompt` string or a borrowed slice of token IDs. Supply the full history for each conversation. Return `true` to continue from the token callback and `false` to cancel. Decode complete UTF-8 sequences across token boundaries. The result gives token counts, finish reason and device state.
- The [measurement example](examples/measure.rs) compares two consecutive requests against a JSON array of expected IDs. Use it with a separate JSON array of input IDs and the same GGUF used to create the reference.

## Embeddings

`info` reports `embeddings` with the vector size and pooling modes when the selected module provides them. `embed` then pools one vector per input with the resident weights.

```rust
let mut vectors = Vec::new();
let stats = engine.embed(&json!({"input": ["first text", "second text"]}), &[], &mut |_, values| {
    let mut unit = values.to_vec();
    lwie::normalize(&mut unit);
    vectors.push(unit);
    true
})?;
```

Pass texts in `input`, or pass token inputs concatenated in the slice with their sizes in `lengths`. The callback receives each input's index and its unnormalized `f32` values in order. Return `false` to cancel the remaining inputs. `embed` fails, before the callback, at a vector whose size is not the declared one. `normalize` scales a vector to unit Euclidean length. A module without embeddings refuses with `EMBEDDINGS_UNSUPPORTED`. The Qwen3.5 module on Apple M5 Pro provides 4,096 values with last-token pooling. Its [device measurements](../docs/architecture/embeddings.md#measurements-on-apple-m5-pro) are open. The [embeddings example](examples/embeddings.rs) reports vectors, time and device memory for prepared input IDs.

## Counting tokens

`Counter::open(&engine.info()?)` reads the tokenizer of the loaded model again and none of its weights. The counter can go to another thread and works while the engine generates.

```rust
let config = engine.info()?;
let mut counter = lwie::Counter::open(&config)?;
let tokens = counter.count(&config, &json!({"messages": messages}))?;
```

`count` takes the request that `run` would take, with its `overrides`, and returns the tokens of its prompt, also when it is longer than the context. After a reply, Qwen4 can go on from the tokens that it wrote in place of those that its text gives, so `prompt_tokens` can differ slightly from the count. `serves` tells whether a counter still fits the loaded model. A module that cannot count returns `COUNTING_UNSUPPORTED`.

## Controlling a separate process

Enable the optional `service` feature for a [local administration client](../control/README.md). The default SDK links the inference interface only.

## Logging

Use the host application’s Rust `log` subscriber. Select `info` to observe model loads and releases, or `debug` for selection and request boundaries. The application owns formatting and output.

## Measure a loaded request

The [benchmark adapter](examples/benchmark.rs) uses `Engine::from_paths` with the pinned module search path, automatic model selection and public load, generation and eject operations. Follow the [benchmark protocol](../benchmarks/README.md#native-adapters) to freeze prepared input IDs, build settings and reference outputs. The [measurement example](examples/measure.rs) also supports a direct two-visit check with a local input and reference. The [replay example](examples/replay.rs) serves an array of requests twice on one loaded model and records every token, byte and arrival time, so two load settings can be compared. The [IDs example](examples/ids.rs) continues sequences of token IDs, and [a tool](../benchmarks/tools/routes.py) compares its replies with those of another route to the engine. The [repeat example](examples/repeat.rs) checks that a seed repeats a reply after other requests and in a fresh process. The [token scores example](examples/token_scores.rs) checks that asking for [the scores of tokens](../daemon/README.md#token-scores) changes no reply, and compares the values of generated and read tokens.
