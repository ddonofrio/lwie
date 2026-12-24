# Checking the Qwen4 compute library

Follow the [target guide](../DEVELOPMENT.md). From this directory run

```sh
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

[The contributor checks](../../../../scripts/README.md) run both on macOS and Linux. [The model tests](tests/qwen4.rs) write the two headers of the supported file and leave the weights as a hole, so each model reports 32 GB and occupies less than one megabyte. Use a temporary folder on a file system with sparse files, such as APFS or ext4. [The fixture](tests/fixtures/qwen4.rs) repeats the tensor table of [issue #46](https://github.com/ddonofrio/lwie/issues/46) on its own, so an error in the binder's table fails the tests. An error in both passes them, and the real file is the check for that.

[The reference tests](tests/reference.rs) compare each stage with what llama.cpp gives on a tiny model. The limits leave room for another order of sums and another exponential. [The generator](tests/fixtures/reference/generate.cpp) states how to write the fixtures again. Change its model and [the one of the test](tests/fixtures/reference.rs) together.

## Check the expert pass

[The layout tests](tests/expert.rs) run anywhere. [The device program](tests/expert_pass_metal.swift) needs an M5 and the files that [the fixture](examples/expert_fixture.rs) writes. Its `check` mode compares every kernel with the scalar decoders, `convert` checks and times the change of layout, and `time` measures the kernels. [The protocol](../expert-pass.md#commands) has the commands.

## Check the offline studies

[The routing tests](tests/routing.rs) use synthetic routes. The misses of adaptive replacement come from [a program that calls Splash's own recycler](tests/fixtures/routing/generate.cpp), and the optimum is compared with a search over every choice in 400 small cases.

[The head tests](tests/head.rs) compare every [bound on the output head](../head.md) with full scoring on synthetic blocks, and give each kind of bound the input that reaches it.

## Check the real file

Pass the first file of the model. The example reads the two headers only.

```sh
cargo run --locked --example directory -- MODEL-00001-of-00002.gguf > directory.txt
shasum -a 256 directory.txt
```

It prints one sorted line per tensor, then binds the model. Expect `912 tensors match the supported file`, exit status zero and the digest in the [development note](../../../../.agents/notes/2026-12-24-qwen4-module-base.md). A mismatch keeps the listing and reports the first difference.
