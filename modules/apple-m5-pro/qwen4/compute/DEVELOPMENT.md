# Checking the Qwen4 compute library

Follow the [target guide](../DEVELOPMENT.md). From this directory run

```sh
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

[The contributor checks](../../../../scripts/README.md) run both on macOS and Linux. The device layer builds only on Apple silicon, and [its tests](tests/metal.rs) run on any such Mac, the one of the CI included. [The build script](build.rs) compiles the bridge with the Apple command line tools.

[The model tests](tests/qwen4.rs) write the two headers of the supported file and leave the weights as a hole, so each model reports 32 GB and occupies less than one megabyte. Use a temporary folder on a file system with sparse files, such as APFS or ext4. [The fixture](tests/fixtures/qwen4.rs) repeats the tensor table of [issue #46](https://github.com/ddonofrio/lwie/issues/46) on its own, so an error in the binder's table fails the tests. An error in both passes them, and the real file is the check for that.

[The reference tests](tests/reference.rs) compare each stage with what llama.cpp gives on a tiny model. The limits leave room for another order of sums and another exponential. [The generator](tests/fixtures/reference/generate.cpp) states how to write the fixtures again. Change its model and [the one of the test](tests/fixtures/reference.rs) together.

[The routing tests](tests/routing.rs) use synthetic routes. The misses of adaptive replacement come from [a program that calls Splash's own recycler](tests/fixtures/routing/generate.cpp), and the optimum is compared with a search over every choice in 400 small cases.

[The head tests](tests/head.rs) compare every [bound on the output head](../head.md) with full scoring on synthetic blocks, and give each kind of bound the input that reaches it.

## Check the real file

Pass the first file of the model. The example reads the two headers only.

```sh
cargo run --locked --example directory -- MODEL-00001-of-00002.gguf > directory.txt
shasum -a 256 directory.txt
```

It prints one sorted line per tensor, then binds the model. Expect `912 tensors match the supported file`, exit status zero and the digest in the [development note](../../../../.agents/notes/2026-12-24-qwen4-module-base.md). A mismatch keeps the listing and reports the first difference.

## Add a kernel

1. Write `src/NAME.metal` and `src/NAME.rs`, as [the embedding](src/embedding.rs) does. The Rust side compiles the pipelines once and has an `encode` function that takes a `Command` and views. It adds no barrier: the caller decides what waits.
2. Take the weights with `Weights::view`, from the tensors that the binder names. Resolve the views before the first command. A layout that keeps the bytes of the file can be written over the view after the load and before any command.
3. Test it in `tests/` on synthetic weights against the scalar decoders. A test for Apple silicon runs in the CI, whose Mac is another chip, so a kernel that needs the matrix units of the M5 Pro asks for the device first.
4. Add a stage check for the real model.

A command runs its dispatches at the same time unless `barrier` stands between them. Commands run in the order of their commits, so a chain of several can be committed before the host waits for the last. Metal orders them by whole buffers, so memory that two commands should use at the same time belongs in two buffers.

Kernels compile in fast math. Compile a kernel that has to give the bits of another one with `safe_library`, and compare it with `Report::equal_bits`.

## Check a kernel on the real model

[The stage check](examples/stage_check/main.rs) runs the scalar reference over token sequences and shows a check each [stage](src/reference/mod.rs) as it ends, with its input and its output. The check runs its kernel on that input.

```sh
cargo run --release --locked --example stage_check -- MODEL-00001-of-00002.gguf embedding
cargo run --release --locked --example stage_check -- MODEL-00001-of-00002.gguf embedding-zeros
```

It prints the root mean square and the largest error of each output, both over the root mean square of the scalar result, and exits with an error when the largest one passes the limit of the kernel. `embedding` has to pass and `embedding-zeros`, a kernel that writes zeros, has to fail. A third argument names a file of sequences, one line of token IDs for each. The reference takes about 25 tokens a second.

To add a check, write a module in [the folder of the checks](examples/stage_check/checks/mod.rs) and list it in `CHECKS`.

`attention` runs a text through passes of 1 to 16 rows, some of them trees with wrong guesses. Past 2,051 tokens it also compares the positions that each row attends to, and prints how many choices change because the index keys are in BF16. Give it sequences of 3,000 to 8,000 tokens for that.

## Time the attention

[The timing](examples/attention_time.rs) fills a synthetic history and needs no model. It prints one line for each history, number of rows, part and form of the kernel.

```sh
cargo run --release --locked --example attention_time -- 6
```

Lengths after the rounds replace the two short histories. Past 2,051 tokens it times the scores and the choice of blocks too.

```sh
cargo run --release --locked --example attention_time -- 6 1000 2000 4000 8000 32000 100000 131000
```

[The tests of the choice](tests/choice.rs) leave out a full context, which allocates 1.5 GB. Run it on the Mac mini with `cargo test --release --locked --test choice -- --ignored`.

## Measure the memory plan

[The hold](examples/hold_memory/main.rs) loads the model, allocates every part of the plan, fills the expert store from the file and reads it on the device once a second. It prints the footprint, the memory pressure and the swap, and stops when swap grows or the footprint passes the plan.

```sh
cargo run --release --locked --example hold_memory -- MODEL-00001-of-00002.gguf --context 131072 --seconds 600
```

It takes almost all the memory of the machine. Stop Splash and `lwied` first.
