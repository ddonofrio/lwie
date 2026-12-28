# Developing the Qwen4 entry point

Follow [the module guide](../DEVELOPMENT.md). Run `cargo test -p lwie-module-qwen4` from the root. [The tests](tests/module.rs) call the exported entry with the synthetic model of the [compute library](../compute/tests/fixtures/qwen4.rs).

`probe` and the plan run on macOS and Linux. A load ends with an error on a machine that is not an Apple M5 Pro. [The request tests](tests/serve.rs) run the module's steps on an engine that replays a script, in passes of 1 to 16 tokens. [The loop tests](tests/generate.rs) run the real speculation loop over a target that counts. The part that joins them to the device is in [`generate.rs`](src/generate.rs) and compiles on Apple silicon only.

[The tokenizer tests](tests/tokenizer.rs) use [a part of the vocabulary](../fixtures/tokenizer.json): each token and merge that the texts can reach. Their answers come from the `tokenizers` package, with the settings that Splash gives this model. [The generator](../fixtures/tokenizer.py) states its sources and writes the character classes of the split pattern too. Two more tests need files from outside the repository.

```sh
python3 modules/apple-m5-pro/qwen4/fixtures/tokenizer.py qwen3_5.js --full tables.json
LWIE_TOKENIZER_TABLES=$PWD/tables.json cargo test --release -p lwie-module-qwen4 --test tokenizer -- --ignored --nocapture random
LWIE_QWEN4_MODEL=MODEL-00001-of-00002.gguf cargo test --release -p lwie-module-qwen4 --test tokenizer -- --ignored --nocapture model_file
```

The first compares 200,000 random texts over the whole vocabulary. The second reads the header of the real model.

## Compare the routes

The engine's program, the SDK and HTTP have to give the same token IDs for the same seed. Build the workspace in release mode and name the module's library in `LWIE_MODULE_PATH`. `prompts.txt` has a line of token IDs for each prompt. The arm `1x4r` is the shape that a request with a seed gets. All three run at temperature 1, so the check covers the path of the seed too.

```sh
cargo run --release --locked --manifest-path modules/apple-m5-pro/qwen4/compute/Cargo.toml --example speculate -- MODEL DRAFT prompts.txt 1024 --seed 7 --arms 1x4r --stops 248044,248046 > program.jsonl
cargo run --release --locked -p lwie --example ids -- MODEL prompts.txt 1024 7 > sdk.jsonl
python3 benchmarks/tools/routes.py http prompts.txt 1024 7 > http.jsonl
python3 benchmarks/tools/routes.py compare program.jsonl sdk.jsonl http.jsonl
```

The third line needs a running `lwied` with the model. Only one route can hold the model at a time, so eject it before the next one. `compare` fails at the first token that differs and prints the rates.

## Check that a seed repeats a reply

[The program](../../../../sdk/examples/repeat.rs) states the rule of [issue #93](https://github.com/ddonofrio/lwie/issues/93): a request with a seed gives the same tokens in a fresh process, after a hundred other requests, after long replies of another kind of text have filled the expert store, and after a request with the same instructions, whose [copy of the state](../prefix-reuse.md) it uses. It covers code, prose and a prompt with instructions, sampled and at temperature 0. It starts itself once for each fresh process, so it loads the model seven times, and ends with an error at the first case that differs.

```sh
cargo run --release --locked -p lwie --example repeat -- MODEL 256 > repeat.jsonl
```

The lines hold the experts that the traffic in between had to read. A run in which they are zero has not moved the store and proves less. In the lines after `a prompt with the same start`, `cached_tokens` has to be above zero. The last three lines are the control: another seed has to give another sampled reply.

## Time a second turn

[The program](../../../../sdk/examples/turns.rs) takes the frozen prompts of issue #42. `turn` prints the time to the first token of a second turn that goes on, of one with an edited reply, and of the same turn read whole. `generate` prints the time of whole prompts and the rate of their replies, with the `prefix_snapshots` of its settings. Set that to 3 in `settings.json` to time the reuse, because the default is 0. The prompts have instructions, a query and the result of a call, so that each copy has its place. Each round has its own seed: processes with another number of copies give the same `reply`, and only their cost differs. `NAME:COUNT` takes the first characters of a text. The program sets `expert_uses` to `off` unless its settings name it, so every load starts alike.

```sh
cargo run --release --locked -p lwie --example turns -- MODEL prompts.json code-32k:32000,code-32k 3 turn > turns.jsonl
cargo run --release --locked -p lwie --example turns -- MODEL prompts.json code-32k:16000,code-32k 4 generate settings.json > copies.jsonl
```

Time each process under [the rule for a steady Mac](../../../../benchmarks/steady.md), in mirrored order, and leave out the line `first visit`.

The first reply is sent back without its reasoning field, so its text also shows whether the template gives back the tokens that the model wrote: `cached_tokens` then counts nearly the whole first turn.

The SDK compares the `hardware` value with the device before it probes a file.
