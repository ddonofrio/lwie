# Developing the Qwen4 entry point

Follow [the module guide](../DEVELOPMENT.md). Run `cargo test -p lwie-module-qwen4` from the root. [The tests](tests/module.rs) call the exported entry with the synthetic model of the [compute library](../compute/tests/fixtures/qwen4.rs).

`probe` and the plan run on macOS and Linux. A load ends with an error on a machine that is not an Apple M5 Pro. [The request tests](tests/serve.rs) run the module's steps on an engine that replays a script, in passes of 1 to 16 tokens.

[The tokenizer tests](tests/tokenizer.rs) use [a part of the vocabulary](../fixtures/tokenizer.json): each token and merge that the texts can reach. Their answers come from the `tokenizers` package, with the settings that Splash gives this model. [The generator](../fixtures/tokenizer.py) states its sources and writes the character classes of the split pattern too. Two more tests need files from outside the repository.

```sh
python3 modules/apple-m5-pro/qwen4/fixtures/tokenizer.py qwen3_5.js --full tables.json
LWIE_TOKENIZER_TABLES=$PWD/tables.json cargo test --release -p lwie-module-qwen4 --test tokenizer -- --ignored --nocapture random
LWIE_QWEN4_MODEL=MODEL-00001-of-00002.gguf cargo test --release -p lwie-module-qwen4 --test tokenizer -- --ignored --nocapture model_file
```

The first compares 200,000 random texts over the whole vocabulary. The second reads the header of the real model.

The SDK compares the `hardware` value with the device before it probes a file.
