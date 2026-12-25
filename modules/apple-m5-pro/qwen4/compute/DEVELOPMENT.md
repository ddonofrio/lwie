# Checking the Qwen4 compute library

Follow the [target guide](../DEVELOPMENT.md). From this directory run

```sh
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

[The contributor checks](../../../../scripts/README.md) run both on macOS and Linux. The device layer builds only on Apple silicon, and [its tests](tests/metal.rs) run on any such Mac, the one of the CI included. [The build script](build.rs) compiles the bridge with the Apple command line tools.

[The model tests](tests/qwen4.rs) write the two headers of the supported file and leave the weights as a hole, so each model reports 32 GB and occupies less than one megabyte. Use a temporary folder on a file system with sparse files, such as APFS or ext4. [The fixture](tests/fixtures/qwen4.rs) repeats the tensor table of [issue #46](https://github.com/ddonofrio/lwie/issues/46) on its own, so an error in the binder's table fails the tests. An error in both passes them, and the real file is the check for that.

[The reference tests](tests/reference.rs) compare each stage with what llama.cpp gives on a tiny model. The limits leave room for another order of sums and another exponential. [The generator](tests/fixtures/reference/generate.cpp) states how to write the fixtures again. Change its model and [the one of the test](tests/fixtures/reference.rs) together.

## Check the expert pass

[The layout tests](tests/expert.rs) run anywhere. [The device program](tests/expert_pass_metal.swift) needs an M5 and the files that [the fixture](examples/expert_fixture.rs) writes. Its `check` mode compares every kernel with the scalar decoders, `convert` checks and times the change of layout, and `time` measures the kernels. [The protocol](../expert-pass.md#commands) has the commands.

## Check the offline studies

[The routing tests](tests/routing.rs) use synthetic routes. The misses of adaptive replacement come from [a program that calls Splash's own recycler](tests/fixtures/routing/generate.cpp), and the optimum is compared with a search over every choice in 400 small cases.

[The expert store tests](tests/expert_store.rs) give its account the loads of the offline replay, with every policy, and compare its reads with bytes written to a sparse model. [The device tests](tests/expert_slots.rs) look the experts up with a kernel, as a pass does. Run them once with `MTL_DEBUG_LAYER=1` after a change to the views: the conversion reads from offsets inside a page.

[The head tests](tests/head.rs) compare every [bound on the output head](../head.md) with full scoring on synthetic blocks, and give each kind of bound the input that reaches it.

[The n-gram tests](tests/ngram.rs) fill the n-gram tensors of the sparse model with pseudo-random values. The store is compared with the bytes of the file on every machine, and the kernels with the scalar reference on Apple silicon.

[The output tests](tests/output.rs) compare the selection with a full sort, on Apple silicon also the kernels, and the sampler with [the odds](tests/fixtures/output/generate.py) of the fidelity tool and with every small case of top_p.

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

Do not read or write `bfloat` in memory that is `coherent(device)`. The Mac that runs GitHub's checks is a virtual Apple M1, and a kernel of a few lines that does so hangs there ([QWEN4-36](../../../../.agents/investigations/qwen4-36.md)). `ushort`, `half` and `uint2` work, so share the same bits as `ushort` and convert them with `as_type`, as `COHERENT_BF16` of `src/expert_pass.metal` does. After a hang that Mac has no usable device for some minutes, and the tests that follow fail too.

A command runs its dispatches at the same time unless `barrier` stands between them. Commands run in the order of their commits, so a chain of several can be committed before the host waits for the last. Metal orders them by whole buffers, so memory that two commands should use at the same time belongs in two buffers.

Kernels compile in fast math. Compile a kernel that has to give the bits of another one with `safe_library`, and compare it with `Report::equal_bits`.

## Check a kernel on the real model

[The stage check](examples/stage_check/main.rs) runs the scalar reference over token sequences and shows a check each [stage](src/reference/mod.rs) as it ends, with its input and its output. The check runs its kernel on that input.

```sh
cargo run --release --locked --example stage_check -- MODEL-00001-of-00002.gguf embedding
cargo run --release --locked --example stage_check -- MODEL-00001-of-00002.gguf embedding-zeros
```

It prints the root mean square and the largest error of each output, both over the root mean square of the scalar result, and exits with an error when the largest one passes the limit of the kernel. `embedding` has to pass and `embedding-zeros`, a kernel that writes zeros, has to fail. `recurrent` checks [the recurrent step](../recurrent-step.md) one row at a time and in trees, and `recurrent-late`, which reads the products of the row before, has to fail. A third argument names a file of sequences, one line of token IDs for each. The reference takes about 25 tokens a second.

The dense products have four checks. `dense` runs the choices of the module, `dense-registers` and `dense-matrix` one unit for all of them, and `dense-unprepared`, which reads matrices in the order of the file, has to fail. Each compares passes of 1, 2, 3, 4, 8, 11 and 16 rows and prints the worst block of each matrix.

The mixes have eight in the same way: `mixes`, `mixes-registers`, `mixes-matrix`, `mixes-once`, which computes the scales of the streams once, `mixes-given`, which computes them with the add in a dispatch before, `mixes-before`, where that dispatch leaves normed streams, `mixes-split`, whose first half gives each stream of its outputs a group, and `mixes-unnormed`, whose kernels expect normed streams and which has to fail. Each covers both mixes of every block, the output mix, the stream weights, and a product that adds into the streams with those weights.

The expert step has three checks: `expert-step` with the kernels that wait, `expert-guesses` with the guesses for reading ahead as well, and `expert-host-step`. All use a store of few slots, so that most passes miss experts. They list every row whose experts differ, with both scores, and fail if those do not tie.

`output` runs the head and its selection over every row, in passes of the same sizes. The selection has to equal a full sort of the kernel's own scores. The program prints each place where it differs from the scalar scores, with both scores, because tokens closer than the error of the product can swap. It also prints the overlap of the odds. `output-registers` does the same with the product in registers for every size, which shows what the matrix units cost in fidelity. `output-unprepared` has to fail.

To add a check, write a module in [the folder of the checks](examples/stage_check/checks/mod.rs) and list it in `CHECKS`.

`attention` runs a text through passes of 1 to 16 rows, some of them trees with wrong guesses. Past 2,051 tokens it also compares the positions that each row attends to, and prints how many choices change because the index keys are in BF16. Give it sequences of 3,000 to 8,000 tokens for that. It computes the rows in f64 and prints how far the kernel, the same kernel in safe math and the f32 reference are from them. The slant it prints is the part of an error that follows the values: rounding leaves none, and a defect that always errs to one side does.

`attention-units` does the same with the forms in the matrix units, which round queries and weights to BF16, and gives each value a bound of its own. `attention-zeros` and `attention-late`, where a row stores the values of the token before its own, have to fail.

## Time the recurrent step

[The timing](examples/recurrent_step/timing.rs) runs the 30 recurrent blocks on synthetic rows, for several trees and several numbers of kept rows that wait. Run it alone on the machine.

```sh
cargo run --release --locked --example recurrent_step -- 100
```

## Time the attention

[The timing](examples/attention_time.rs) fills a synthetic history and needs no model. It prints one line for each history, number of rows, part and form of the kernel. The part `Empty` is a command that does nothing, and shows what a command costs by itself.

```sh
cargo run --release --locked --example attention_time -- 6
```

Lengths after the rounds replace the short histories. Past 2,051 tokens it times the scores and the choice of blocks too.

```sh
cargo run --release --locked --example attention_time -- 6 1000 2000 4000 8000 32000 100000 131000
```

[The tests of the choice](tests/choice.rs) leave out a full context, which allocates 1.5 GB. Run it on the Mac mini with `cargo test --release --locked --test choice -- --ignored`.

## Time the dense products

[The program](examples/dense_time/run.rs) reads the weights of the real model. Stop Splash and `lwied` first, and leave the machine idle.

```sh
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf screen > screen.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf chain > chain.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf time > time.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf head > head.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf head-after > head-after.tsv
```

`screen` runs every valid choice for each shape of matrix in two rounds, and holds the weights twice, 5 GB. `chain` does the same in four rounds for the choices over rows of f32, each product waiting for the one before, and the choices of the module come from it. `head` compares the head alone, twice, in parts and after other products. `head-after` compares kernels of the head behind the projections at 4, 8 and 16 rows. `time` runs the choices of the module in 12 rounds, for each shape, for the projections that Splash's profile counts and for the whole pass. In `free` the products of a command run at once. In `chain` each waits for the one before. `best` and `again` are the same kernels, so their difference is the noise, and `read` only reads the bytes. A number after the mode sets the rounds, and in `screen` and `chain` the start of a name after it, such as `Q5_K`, times only those matrices. The columns are the median, least and most milliseconds, the same for the difference with `best` round by round, and the rate.

## Time the chain of a block

[The program](examples/block_chain/run.rs) needs the same idle machine as the dense products.

```sh
cargo run --release --locked --example block_chain -- MODEL-00001-of-00002.gguf mixes > mixes.tsv
cargo run --release --locked --example block_chain -- MODEL-00001-of-00002.gguf rows > rows.tsv
cargo run --release --locked --example block_chain -- MODEL-00001-of-00002.gguf splits > splits.tsv
cargo run --release --locked --example block_chain -- MODEL-00001-of-00002.gguf chain > chain.tsv
cargo run --release --locked --example block_chain -- MODEL-00001-of-00002.gguf place > place.tsv
```

`mixes` runs the choices for each half of a mix over the 80 mixes of the blocks. `rows` runs the whole mixes at 1, 2, 4, 8 and 16 rows and prints the rise over one row, with the scales computed by every group (`each`) or once (`once`, and `shared` with the choices of `each`), or by a dispatch before that leaves the scales (`given`) or normed streams (`before`). `splits` spreads the streams of the first half over two or four groups. `chain` runs the dense part of the 40 blocks as [the journal entry](../../../../.agents/investigations/qwen4-32.md) cuts it. It first prints how far the last row of each cut is from that of `fused`. A large difference means that a cut computes something else. The last lines give the time of a wait. `place` looks for why the mixes take longer in a pass than alone: it times them in commands of their own, after a dispatch that rewrites the streams, and as the chain less the same chain without them.

## Time the expert step

[The program](examples/expert_step_time/main.rs) runs the 40 blocks as a chain over [recorded routes](../routing.md#input). Stop Splash and `lwied` first, and leave the machine idle.

```sh
cargo run --release --locked --example expert_step_time -- MODEL-00001-of-00002.gguf CODE-1 PROSE-1 CODE-2 PROSE-2 --prompts 125,90,120,103
```

It prints two tables, with every expert in memory and with the misses of two sizes of store. [QWEN4-36](../../../../.agents/investigations/qwen4-36.md) explains the arms. The first part holds two stores of 3,200 slots, 11 GB. The second fills up to 8,866, 15.1 GB. `--miss-arms 0,1,2` takes only those arms, and `--rounds 0` leaves out the first part.

## Time the head

[The program](examples/head_time/run.rs) times the head on the real matrix. Stop Splash and `lwied` first, and leave the machine idle.

```sh
cargo run --release --locked --example head_time -- MODEL-00001-of-00002.gguf > head.tsv
```

`Head` is the product with its selection and `Again` repeats it, so their difference is the noise. `Scores` is the product alone, and `Registers` and `Matrix` are the product in one unit. `Blocks` and `Tokens` are the two kernels of the selection apart, `Select(keep, simds)` both together, with the tokens it keeps and the SIMD groups of its first kernel, and `Read` only reads the bytes. Every command first reads 64 MB, because a head with a command of its own takes longer than one after other work. `Nothing` is that read alone, and each time is what the arm adds to it in the same round. The columns are the median, least and most milliseconds and the same for the difference with `Head`, round by round. The last lines give the time of the sampler and of the slow path on the CPU.

With the word `screen` at the end, the program times the product with every choice of the matrix units at 4, 8 and 16 rows. `after` runs it behind the read of the same command, as in a pass, and `alone` in a command of its own.

## Measure the memory plan

[The hold](examples/hold_memory/main.rs) loads the model, allocates every part of the plan, fills the expert store from the file and reads it on the device once a second. It prints the footprint, the memory pressure and the swap, and stops when swap grows or the footprint passes the plan.

```sh
cargo run --release --locked --example hold_memory -- MODEL-00001-of-00002.gguf --context 131072 --seconds 600
```

It takes almost all the memory of the machine. Stop Splash and `lwied` first.
