# Checking the compute library

Follow the [target guide](../DEVELOPMENT.md). From this directory use a stable Rust toolchain, Apple command line tools and the M5 Pro for the device checks.

```sh
cargo test --locked
cargo test --locked --test mtp
swift tests/delta_output_metal.swift src/delta_output.metal
swift tests/delta_chain_metal.swift src
swift tests/attention_chain_metal.swift src
```

For tokenizer and chat parity set `LWIE_TEST_GGUF` to the local OmniCoder-9B Q8_0 path and run these individually.

```sh
cargo test --locked --release --test local_tokenizer -- --ignored
cargo test --locked --release --lib sampling_chat_format_matches_the_reference_engine -- --ignored
```

The remaining ignored tests target specific models, external fixtures and device conditions. Select each explicitly after checking its requirements. Keep the final newlines of text fixtures intact because token positions depend on every byte.
