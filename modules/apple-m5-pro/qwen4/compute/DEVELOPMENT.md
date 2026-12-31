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

[The speculation tests](tests/speculation.rs) run the loop over every draw of small targets and drafts and compare the odds of each text. [An example](examples/lookup/main.rs) counts how often the tokens copied from a recorded text are right, and needs no model. Keep every random choice of the loop behind `Draws`, or the enumeration misses it. [The device test](tests/speculation_device.rs) runs whole replies over the engine on a small made model. It runs the passes of each greedy reply again: every token has to be the best one of the row before it, and the kept rows have to be those of the scalar reference, which takes the experts that the engine chose. Rounding can swap two experts with almost the same score, so a right reply can leave the text of plain steps.

[The n-gram tests](tests/ngram.rs) fill the n-gram tensors of the sparse model with pseudo-random values. The store is compared with the bytes of the file on every machine, and the kernels with the scalar reference on Apple silicon.

[The tests of the two parts](tests/head_parts.rs) check every weight of the split head and its norms, and on Apple silicon that skipping tokens changes no bit of a selection, for rows in f32 and in BF16.

[The output tests](tests/output.rs) compare the selection with a full sort, on Apple silicon also the kernels, and the sampler with [the odds](tests/fixtures/output/generate.py) of the fidelity tool and with every small case of top_p.

## Check the waits between SIMD groups

A GPU can give right results for a long time with a `threadgroup_barrier` missing. [The test of the choice](tests/choice_apart.rs) runs on Linux, on each pull request. It compiles the kernels that choose the 512 blocks as C++, over [the part of Metal that they need](tests/apart/metal.h), and runs each SIMD group alone up to the next wait of its threadgroup, first in order and then backward. [The program](tests/apart/choice.cpp) compares every list with a scalar choice. A second test removes the wait that [QWEN4-95](../../../../.agents/investigations/qwen4-95.md) missed and expects the program to notice.

It needs Clang 16 or newer as `clang++`, or the name of another one in `CLANGXX`. It takes about half a minute. It covers the group waits of `lwie_choice_score`, `lwie_choice_select`, `lwie_choice_queries`, `lwie_choice_near`, `lwie_choice_settle` and the three `lwie_sift` kernels. Run a new kernel that shares threadgroup memory between SIMD groups in it too. The run does not show a lost wait whose absence changes no list with this order of the groups: the [note](../../../../.agents/notes/2026-12-29-lost-waits.md) lists them.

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

Kernels compile in fast math. Compile a kernel that has to give the bits of another one with `safe_library`, and compare it with `Report::equal_bits`. If fast math gives equal bits on the M5 Pro, `library_alike` keeps it there and takes safe math on other chips: GitHub's M1 rounds the same formula apart in two kernels. So only the device tests on the M5 Pro check that fast math keeps those bits, among them the plain rows of `tests/engine.rs`: run them there after a change to such a kernel.

## Check a kernel on the real model

[The stage check](examples/stage_check/main.rs) runs the scalar reference over token sequences and shows a check each [stage](src/reference/mod.rs) as it ends, with its input and its output. The check runs its kernel on that input.

```sh
cargo run --release --locked --example stage_check -- MODEL-00001-of-00002.gguf embedding
cargo run --release --locked --example stage_check -- MODEL-00001-of-00002.gguf embedding-zeros
```

It prints the root mean square and the largest error of each output, both over the root mean square of the scalar result, and exits with an error when the largest one passes the limit of the kernel. `embedding` has to pass and `embedding-zeros`, a kernel that writes zeros, has to fail. `recurrent` checks [the recurrent step](../recurrent-step.md) one row at a time and in trees, and `recurrent-late`, which reads the products of the row before, has to fail. A third argument names a file of sequences, one line of token IDs for each. The reference takes about 25 tokens a second.

The dense products have four checks. `dense` runs the choices of the module, `dense-registers` and `dense-matrix` one unit for all of them, and `dense-unprepared`, which reads matrices in the order of the file, has to fail. Each compares passes of 1, 2, 3, 4, 8, 11 and 16 rows and prints the worst block of each matrix.

The mixes have seven in the same way: `mixes`, `mixes-registers`, `mixes-matrix`, `mixes-each`, which computes the scales of the streams in every group, `mixes-given`, which computes them with the add in a dispatch before, `mixes-before`, where that dispatch leaves normed streams, and `mixes-unnormed`, whose kernels expect normed streams and which has to fail. Each covers both mixes of every block, the output mix, the stream weights, and a product that adds into the streams with those weights.

The expert step has three checks: `expert-step` with the kernels that wait, `expert-guesses` with the guesses for reading ahead as well, and `expert-host-step`. All use a store of few slots, so that most passes miss experts. They list every row whose experts differ, with both scores, and fail if those do not tie.

`output` runs the head and its selection over every row, in passes of the same sizes. The selection has to equal a full sort of the kernel's own scores. The program prints each place where it differs from the scalar scores, with both scores, because tokens closer than the error of the product can swap. It also prints the overlap of the odds. `output-registers` does the same with one kernel in registers for every size, which shows what the matrix units cost in fidelity. The selection that skips tokens has to equal the one that scores them all. `output-mixed` gives each token the low bits of another one and has to fail.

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

## Time a long context

[The program](examples/long_context/time.rs) reads a text of the real model in passes of 16 tokens and stops at each length of `--at`. There it times passes of 1 and 8 rows, whole and then part by part. With `--rows 1,2,4,8` it times passes of those sizes in turns instead, each first with the experts that it misses and again over the same tokens with them in memory. The second reading gives what a further row costs at each length, without the SSD. Run the stage check of the attention first, and leave the machine idle.

```sh
cargo run --release --locked --example long_context -- MODEL-00001-of-00002.gguf SEQUENCES --at 1000,32000,100000 > long.tsv
```

| Line | Columns |
| --- | --- |
| `room` | The tokens of the text when the store changed its size, its slots before and after, the milliseconds of the change, then the missing experts and the mean milliseconds of a pass of 16 rows, in the 256 tokens before the change and in those after it |
| `pass` | The tokens before the visit, the visit, the rows, the median milliseconds in all and on the device, and the mean missing experts and waits |
| `part` | The same visit with every part in its own command. `Choice` is the scores and the choice of blocks, and `Attention` the store and the reads |
| `memory` | The tokens, the slots and the footprint of the process |

With `--scorings` the program times the ways to choose the blocks on the same tokens, at each length and number of rows. A `scoring` line gives the median pass, how much less than the exact and than the near scores it took, each with quarters, and the scores, the choice and the attention of all blocks in commands of their own. A `shared` line gives the part of its 512 blocks that a row has in common with the row before. `begin` and `end` mark the timed intervals for a program that reads the clock.

After the last length a new text starts, so the store grows back and its passes are timed again. Every timed pass keeps its rows, so the text needs 2,304 tokens past the last length. [The tests of long texts](tests/long.rs) compare the chosen blocks and the rows with the scalar reference only in a release build: `cargo test --release --locked --test long -- --ignored`.

## Time the dense products

[The program](examples/dense_time/run.rs) reads the weights of the real model. Stop Splash and `lwied` first, and leave the machine idle.

```sh
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf screen > screen.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf chain > chain.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf time > time.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf head > head.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf head-after > head-after.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf decode > decode.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf between > between.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf mantissa > mantissa.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf switches > switches.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf cold > cold.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf paired SPLASH/src/build/splash.metallib > paired.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf slim SPLASH/src/build/splash.metallib > slim.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf prompt SPLASH/src/build/splash.metallib > prompt.tsv
cargo run --release --locked --example dense_time -- MODEL-00001-of-00002.gguf beside SPLASH/src/build/splash.metallib > beside.tsv
```

`screen` runs every valid choice for each shape of matrix in two rounds, and holds the weights twice, 5 GB. `chain` does the same in four rounds for the choices over rows of f32, each product waiting for the one before, and the choices of the module come from it. `head` compares the head alone, twice, in parts and after other products. `head-after` compares kernels of the head behind the projections at 4, 8 and 16 rows. `time` runs the choices of the module in 12 rounds, for each shape, for the projections that Splash's profile counts and for the whole pass. In `free` the products of a command run at once. In `chain` each waits for the one before. `best` and `again` are the same kernels, so their difference is the noise, and `read` only reads the bytes. A number after the mode sets the rounds, and in `screen` and `chain` the start of a name after it, such as `Q5_K`, times only those matrices. `decode` compares ways to get the weights out of their codes for the matrix units, and one that multiplies the codes as they are (`late`), in a chain at 3, 4, 8 and 16 rows, for every family of coded weights, the ones whose time grows most with the rows first. Then it gives each way to all the matrices of a pass at once, over the choices of the module, in the arms that start with `all`. A start of a name after the rounds leaves out the other families. A winner goes into the tables of `Choice` in `src/dense_product.rs`. Its arms that end in `decode-only` multiply nothing, and those in `undecoded` multiply bytes as they are, so the two show which part binds. `between` times passes of three rows in a chain. The module runs them with the kernels of four (`best`), and the other arms are kernels compiled for three, in registers and in the matrix units. `picked` then takes the fastest of each family for the whole pass, and the module's choices run at 2, 3, 4, 8, 9 and 16 rows, which shows the steps. `mantissa` screens the choices that put a code into the bits of an FP16 number, over rows of f32 and of BF16. It times the best of each family again, and then the winners over all the matrices of a pass. `switches` runs the projections in the order of a pass and sorted by shape, with the kernels of the module and with one kernel for each format (`few`), and two kernels that do the same work in turn (`turns`). Its lines `cycles` run several kernels in turn over one family: `copies` are pipelines with the same code, and `cycle` kernels with other code. The mean of the kernels alone is what a cycle takes if a change costs nothing. In `warmed` each copy also runs on a few numbers beside the product before its own. `cold` runs other code before every product, so that no kernel finds its code loaded, as in a pass. Its times hold a constant for that code, which `read` shows. It ranks the kernels so for at most nine minutes, the largest families first, and then runs the winners in the order of a pass (`picked`). `paired` runs Splash's own kernels, from the library of its build at `4250b866`, in the same rounds as LWIE's over rows of f32 (`best`) and of BF16 (`bf16-rows`), after a check of Splash's products. It holds the weights in both orders, 5 GB. `slim` takes the same library. It times a shorter kernel with Splash's split of the work (`Choice::slim`) against the module's over BF16 and Splash's, gives the size of their code, and leaves out the matrices of the stream mixes, which the engine multiplies with other kernels. `prompt` takes it too, and times the products of a prompt chunk of 2,048 rows: today's form (`sets-4`), the staged ones, the peak of the matrix units and Splash's kernel, for each family and then for nine blocks in their order. It holds the weights three times, 7 GB, and prints the median, least and most milliseconds, the quotient with `sets-4` with its quartiles, and 1e12 products a second. `beside` compares only the form that a prompt runs with Splash's kernel, in 20 rounds and about a minute. Its first arm is there twice, to show the noise, and two more store the outputs in BF16 or use four SIMD groups. The columns of the other modes are the median, least and most milliseconds, the same for the difference with `best` round by round, and the rate.

## Time a change of kernel

A kernel takes longer when it comes back after others. [The program](examples/kernel_change/run.rs) looks for the rule, without a model. It generates kernels of straight code in six sizes. 1 to 24 of them take turns in a chain of 96 dispatches, with 1 to 512 groups each. The copies have the same code in pipelines of their own, and the kernels with other constants have the same work and the same size.

```sh
cargo run --release --locked --example kernel_change > kernel-change.tsv
```

The column of the code's bytes is the size of a file with that code (`Library::code_bytes`). The file has parts of its own, so compare the sizes with that of the smallest kernel. If the number of kernels sets the limit, the extra time starts at the same count for every size. If the bytes do, it starts at fewer kernels as they grow.

[Another program](examples/kernel_sets/run.rs) compiles the engine's kernels for rows of f32 and then those for rows of BF16. It gives the bytes that each set adds to the process and the seconds. Metal keeps compiled code between runs, so only the first run after a change shows the full time.

```sh
cargo run --release --locked --example kernel_sets -- MODEL-00001-of-00002.gguf
```

[A third program](examples/weights_ahead/run.rs) reads spans of 256 KiB to 64 MiB twice in a row (`again`), followed by another span (`other`), and again after that one (`later`), which shows whether a cache holds them and for how long. Then it times products of one row behind a small kernel, with a part of their weights read beside that kernel, or as much of other weights. It needs no model.

```sh
cargo run --release --locked --example weights_ahead > weights-ahead.tsv
```

## Time the chain of a block

[The program](examples/block_chain/run.rs) needs the same idle machine as the dense products.

```sh
cargo run --release --locked --example block_chain -- MODEL-00001-of-00002.gguf mixes > mixes.tsv
cargo run --release --locked --example block_chain -- MODEL-00001-of-00002.gguf rows > rows.tsv
cargo run --release --locked --example block_chain -- MODEL-00001-of-00002.gguf splits > splits.tsv
cargo run --release --locked --example block_chain -- MODEL-00001-of-00002.gguf chain > chain.tsv
cargo run --release --locked --example block_chain -- MODEL-00001-of-00002.gguf place > place.tsv
```

`mixes` runs the choices for each half of a mix over the 80 mixes of the blocks. `rows` runs the whole mixes at 1, 2, 4, 8 and 16 rows and prints the rise over one row, with the scales computed by every group (`each`) or once (`once`, and `shared` with the choices of `each`), or by a dispatch before that leaves the scales (`given`) or normed streams (`before`). `splits` compares sizes of the first half, with the streams of an output in one, two or four groups. `chain` runs the dense part of the 40 blocks as [the journal entry](../../../../.agents/investigations/qwen4-32.md) cuts it. It first prints how far the last row of each cut is from that of `fused`. A large difference means that a cut computes something else. The last lines give the time of a wait. `place` looks for why the mixes take longer in a pass than alone: it times them in commands of their own, after a dispatch that rewrites the streams, and as the chain less the same chain without them.

## Time the expert step

[The program](examples/expert_step_time/main.rs) runs the 40 blocks as a chain over [recorded routes](../routing.md#input). Stop Splash and `lwied` first, and leave the machine idle.

```sh
cargo run --release --locked --example expert_step_time -- MODEL-00001-of-00002.gguf CODE-1 PROSE-1 CODE-2 PROSE-2 --prompts 125,90,120,103
```

It prints two tables, with every expert in memory and with the misses of two sizes of store. [QWEN4-36](../../../../.agents/investigations/qwen4-36.md) explains the arms. The first part holds two stores of 3,200 slots, 11 GB. The second fills up to 8,866, 15.1 GB. `--miss-arms 0,1,2` takes only those arms, and `--rounds 0` leaves out the first part.

## Time the output head

[The program](examples/head_time/run.rs) times a product with the whole matrix, the selection and the sampler. Stop Splash and `lwied` first, and leave the machine idle.

```sh
cargo run --release --locked --example head_time -- MODEL-00001-of-00002.gguf > head.tsv
```

`Head` is the product with its selection and `Again` repeats it, so their difference is the noise. `Scores` is the product alone, and `Registers` and `Matrix` are the product in one unit. `Blocks` and `Tokens` are the two kernels of the selection apart, `Select(keep, simds)` both together, with the tokens it keeps and the SIMD groups of its first kernel, and `Read` only reads the bytes. Every command first reads 64 MB, because a head with a command of its own takes longer than one after other work. `Nothing` is that read alone, and each time is what the arm adds to it in the same round. The columns are the median, least and most milliseconds and the same for the difference with `Head`, round by round. The last lines give the time of the sampler and of the slow path on the CPU.

With the word `screen` at the end, the program times the product with every choice of the matrix units at 4, 8 and 16 rows. `after` runs it behind the read of the same command, as in a pass, and `alone` in a command of its own.

`skip_time` times [the engine's head](../head.md#skipping-tokens) on the rows that the scalar reference recorded, beside a product with the whole matrix in the order of the others. It first checks that skipping changes no bit of the selection, and gives the distance of both heads from the reference. Each command runs other products first and takes other rows, so that no arm finds the bytes it needs in a cache. The times in the lines `screen` are those of the product alone, with each choice of the kernel over the high bits (`High`) and over both parts (`Apart`). In the lines `time`, `Tiles` is the whole matrix with the selection, `Again` the same for the noise, `Head` the engine's head, `Every` that head without skipping, and the arms with `Many` keep 128 tokens.

```sh
cargo run --release --locked --example skip_time -- MODEL-00001-of-00002.gguf RECORD... > skip.tsv
```

## Generate with the speculation loop

[The program](examples/speculate/main.rs) generates replies and measures them. Its first lines list the options. Stop Splash and `lwied` first, and leave the machine idle.

```sh
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT prompts.txt 1024 --arms 1x4,1x1,0.95x4 --visits 4 > replies.jsonl
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT prompts.txt 1024 --arms 1x4,1x4+3 --visits 4 > copies.jsonl
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT prompts.txt 1024 --temperature 0 --check --registers > strict.jsonl
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT prompts.txt 1024 --temperature 0 --check > greedy.jsonl
```

An arm is the cut of the draft's odds and the children of a row, and the most rows of a pass if there is a third number. An `r` behind makes the choice of rows repeatable, and a `z` judges sampled guesses as at temperature 0. An `s` draws from the odds of the draft without making them flatter. An `l` lets the draft guess from a leading range of the head and [a list](../draft.md#fewer-tokens-to-score), and a `k` from Splash's ranges. Without either, it takes the list when sampling. With `r`, the smallest chance that gets a row is the time that it adds times `--rate`. `--row` gives every row the same time, so `--row 1 --rate 0.3` fixes it at 0.3. The visits go forth and back, so a slow drift of the machine cancels. `--prompts 49,38,42,43` cuts the reference sequences of issue #43 to their prompts. `--check` reads each reply again by plain steps and lists in `check.differing` every position where they take another token, with both scores. The rows of a tree never have all the bits of plain steps, because the [recurrent step](../recurrent-step.md#outputs-from-the-state-before-the-pass) sums them in another order, and two tokens that are nearly tied can change places. `check.control` shows what such an order does by itself: plain steps that write the state after every token against the usual ones, with the largest shift of a score. With `--registers`, the replies should differ about as often as the control, by gaps of the same size, and no more often behind the first row of a pass. [The report](../../../../benchmarks/results/qwen4-speculation/README.md#temperature-0-and-plain-steps) has such a run. The largest shift alone is no limit: it was 3.9 to 6.5 on the first run. Without it, one or two rows use f32 and more use BF16, so more tokens can change. `passes` has every pass of the reply: for each row the one it follows, or -1, the rows that stayed, the experts that were missing, the rows it was encoded for, and in `cycle_ms` the whole cycle with its draft. A `p` behind an arm adds [the profile of its cycles](../cycle-profile.md), and a `w` checks every row that the tree has. In each line, `pass_ms` is the time of the target's pass in a cycle and `device_ms` the part of it with work on the device.

## Read experts ahead

The engine reads ahead by `ReadAhead::START`. `speculate` sets the rule of each arm instead: an arm names it after `@`, and one without a rule reads nothing ahead. [The note](../read-ahead.md) lists the parts of a rule. `--guesses` records what the routes guess and the blocks miss, without reading ahead, and [`read_ahead`](examples/read_ahead.rs) then counts rules over the records on any machine.

```sh
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT prompts.txt 1024 --seed 1 --arms 1x4r@next-block:most=2:misses=4:first=256 > ahead.jsonl
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT prompts.txt 1024 --guesses trace > counted.jsonl
cargo run --release --locked --example read_ahead -- 0 next-block,same-block:most=2,agreed trace-*
```

The field `ahead` of each line has the guesses read, used and late. The rooms are slots that the prompt had borrowed, so an arm without a rule has the same store and pays nothing for them. `rooms_at_end` is 0 if the store had them back before the reply ended.

## Run the plain step

[The engine tests](tests/engine.rs) write [a small model](tests/fixtures/small.rs) with four blocks of the real shapes and made weights. On Apple silicon they compare each captured row, the row of the head and the scores with the scalar reference, and every form of a step with the first one, bit by bit. A step whose pass was lost and ran again has to give the same bits too. They also start each block of the reference from the engine's own streams, which `Engine::trace` copies, so that an error of one block cannot hide in the limit of a whole pass.

[The program](examples/plain_step/main.rs) runs the real model by plain steps. Run the stage checks of every kernel before it, because a wrong result here does not name its kernel. Stop Splash and `lwied` first.

```sh
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf score sequences.txt NEW-FOLDER --prompts 49,38,42,43 --against REFERENCE-FOLDER
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf generate prompts.txt 200 --seed 1
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf time sequences.txt > step.tsv
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf waits sequences.txt > waits.tsv
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf handoffs sequences.txt > handoffs.tsv
```

`score` writes a folder for [the fidelity protocol](../../../../benchmarks/qwen4-fidelity.md). The prompts are those of `texts.json`. With `--against` it compares the captured rows and the row of the head with the folder that [the reference](REFERENCE.md#records) wrote for the same sequences with `--key-values int8`. It prints the median and the largest error of each text, the token of the largest, and the first token above 5%. An error that jumps from one block to the next marks a wrong kernel. Without `--seed`, `generate` takes the best token each time.

With `--rows 8`, `score` reads each text in chains of 8 tokens a pass, for the gate of [the verify pass](../verify-pass.md). `fidelity.py compare --base` compares two sizes. `--registers` names stages to compute without the matrix units and in one way for every number of rows: `experts`, `products`, `mixes`, `attention`, `ngram`, `head`, or `all`. A stage in registers at 8 rows and at 1 row leaves only the other stages to differ. `--unrounded` keeps the outputs of the experts in f32 until their sum, where the engine has BF16.

The dense products of the blocks read rows of BF16 in passes of two rows or more, and the head from three. `--bf16 8` lets both start at eight rows, and a number above 16 keeps every row in f32. `residual.f32` then holds the rounded rows of the head. An engine with a stage in registers always keeps f32.

With `--passes` and `--choices`, `score` replays the passes that a generation recorded. The kept rows have the tokens of the text. The refused ones have the likeliest tokens of the reference that the text does not have at their place. `fidelity.py choices` writes those. Each line of the file of passes is a reply in JSON:

```json
{"prompt": 0, "passes": [{"parents": [-1, 0, 0, 1], "kept": [0, 1]}]}
```

`parents` names for each row the one that it follows, with -1 for the first, and `kept` is the path that stays. The replies to prompt 0 serve text 0, in order. After the last pass comes the first again, and the replay starts at the last token of the prompt. The program prints how many positions passes of each size scored.

`time` reads a text up to `--from` and times the `--steps` tokens after it. In the case `text` the text of `--line` goes on, a code text, and `other` does the same with that of `--other`, a prose text. In `repeated` the last four tokens come again and again, so their experts are in memory. The arms take turns from step to step, and a round reads the text once for each arm, so every arm runs every token. Odd rounds go through the arms in the opposite order, because an arm may be slower after a certain other. The arms whose names hold `state` take turns from reading to reading, because a session keeps that setting. Each line has the medians of a round in milliseconds.

| Column | Content |
| --- | --- |
| `total` | From the call to the result |
| `device` | From the start of the first command to the end of the last |
| `empty` | The part of `device` without a command |
| `encode` | Until the last command was committed |
| `fetch` | The read of the n-gram rows |
| `reads`, `waits` | Mean experts read in a step, and mean blocks that waited for one |
| `total mean` | The mean of `total` |
| `less total`, `less device` | How much shorter than the first arm of its group, as the median over the tokens of the difference for the same token |

`one` and `again` are the same form, the whole step in one command, so their difference is the noise. `early` is the default form. Judge `early` by `total`, because it moves the wait for the n-gram rows, which `device` does not hold. A line that begins with `#` gives the dispatches of a step, or the time of a part when each runs in a command of its own. The parts add up to more than a step.

`waits` shows what the barriers cost. After each step of the case `repeated` that missed no expert it runs the dispatches of that step again, with the experts that the step chose. `whole` has every barrier, and `whole-free` has none, so its outputs are wrong and only its time counts. The difference is the time in which cores wait for the end of a dispatch. `without-passes` leaves out the products of the experts, and `passes` runs only them. So `whole` less `without-passes` is what they take inside a step, to set beside `passes`. Compare `whole` with the step itself in the first line: they should agree.

`handoffs` shows what passes between two commands. The `host` arms serve every block from the host, and the `usual` ones run the default form. In the `named` arms the queue has no residency set, and every command names the buffers that kernels reach by address. In the `kept` arms a thread asks twice a second for the memory to stay resident. The lines about a pause also try slower requests, and none. So do those with `--squeeze`, which hold that many GiB beside the model and can make swap grow. Before them, ten lines show how soon the system takes the memory back without a request. The arms take turns from reading to reading, in both orders. `first` is the first command of a step, `served` those that wait for the host, and `behind` those that the host commits right after another. A line that begins with `#` has the memory after the reading. The other columns are medians in milliseconds, and `total` and `empty` also have their means:

| Column | Content |
| --- | --- |
| `of a step` | Commands of this kind in a step |
| `empty` | The device had no command |
| `commit` | From the end of the command before until the host committed this one, negative if it was early |
| `queue`, `schedule` | From the commit until Metal began to schedule it, and that work |
| `start` | From the later of that and the end of the command before, until the device began |
| `runs` | On the device |

The arms ending in `8-rows` go on with passes of eight tokens. At the end come the first steps after a pause of 1 second and of `--pause` seconds, 60 by default. Memory that nothing keeps resident would show there. `processor` is the processor time of the process before and after the pause. `--squeeze 3` then takes 3 GiB more for 10 seconds, with the thread and without it, and shows whether swap grows and what the next steps cost.

`--slots` holds fewer experts, for any of these programs.

## Time the verify pass

[The tests](tests/verify.rs) compare every row of chains and trees with the scalar reference, on the same small model. They also compare the passes after the commit. Engines that lack one mixer, router, shared expert or mix have to fail that comparison. [The program](examples/verify_pass/main.rs) times passes on the real model. Stop Splash and `lwied` first.

```sh
cargo run --release --locked --example verify_pass -- MODEL-00001-of-00002.gguf rows sequences.txt > rows.tsv
cargo run --release --locked --example verify_pass -- MODEL-00001-of-00002.gguf forms sequences.txt > forms.tsv
cargo run --release --locked --example verify_pass -- MODEL-00001-of-00002.gguf bf16 sequences.txt > bf16.tsv
cargo run --release --locked --example verify_pass -- MODEL-00001-of-00002.gguf parts sequences.txt > parts.tsv
cargo run --release --locked --example verify_pass -- MODEL-00001-of-00002.gguf mixes sequences.txt > mixes.tsv
cargo run --release --locked --example verify_pass -- MODEL-00001-of-00002.gguf kernels sequences.txt > kernels.tsv
cargo run --release --locked --example verify_pass -- MODEL-00001-of-00002.gguf experts sequences.txt > experts.tsv
cargo run --release --locked --example verify_pass -- MODEL-00001-of-00002.gguf short-mixes sequences.txt > short-mixes.tsv
```

`rows` times 1 to 16 rows upward and then downward, first in trees and then with copies of one token, and fits a line to the medians. A tree keeps three tokens of the text. Its other rows are tokens that the model finds likely and the text does not have, so they bring the experts of refused guesses. `forms` times the ways to run a pass at five sizes, in two rounds of mirrored order. `bf16` times trees at six sizes with [the rows of the dense products in BF16](../dense-products.md#rows-in-bf16), each kind of row alone and all together. Its last lines for a size say how much less than `f32` each arm takes, as the median of four rounds, and whether the rounds agree in the sign. `parts` gives each part of a pass commands of its own, at nine sizes. The parts add up to more than a pass, but they show which one grows from a size to the next.

`mixes` compares the usual [mixes](../dense-products.md#the-mixes) with those that norm the streams first (`before`), inside the pass, and the plain rows that these add. `usual` is there twice, to show the noise.

`kernels` runs each finished pass again in other orders, to tell [what a change of kernel costs](../../../../.agents/investigations/qwen4-65.md). Each line compares an arm with `as run` in the same pass, on the device's clock. The lines with a number and a name do so for one kernel: its dispatches run first, all together, and the others keep their order.

`experts` runs each pass once with every form of [the expert products](../expert-pass.md#what-may-close-the-gap), in a rotating order. Only passes with every expert in memory count. Each line has the medians of a form, and of what it saves against the first one: by device time with its quarters and both halves of the run, and by total time.

`short-mixes` does the same as `experts` with [the mixes](../dense-products.md#the-mixes). Its first arm, `long`, has the kernels before the short code, twice. `usual` has the engine's, and `up 8` and `up 16` change the split of the second half at 3 to 8 rows. [`core_groups`](examples/core_groups.rs) needs no model. It times 1 to 256 threadgroups of equal work. The time jumps where the cores hold no more of them.

The times are medians in milliseconds with the columns of the plain step. The commit runs between two passes. `commit` is the time that the host waits for it as a command of its own, and no other figure includes it. `experts` is the mean of the different experts of a block, `missing` those read from the SSD in a pass, and `n-gram reads` the reads of its fetch.

## Run the prompt pass

[The tests](tests/prompt.rs) need the matrix units of the M5 and pass without a check on another chip. The example of the plain step runs the real model. Its file of sequences needs a text as long as the longest prompt. `prompt --after 1024` reads that many tokens of another text of the file before each prompt, so that the store holds the experts of another conversation.

```sh
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf score sequences.txt NEW-FOLDER --chunks --prompts 49,38,42,43 --against REFERENCE-FOLDER
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf prompt long.txt --tokens 1000,8000,32000,100000 > prompt.tsv
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf prompt long.txt --tokens 8000 --arms best,again,width-1024,width-4096 > arms.tsv
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf prime sequences.txt > prime.tsv
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf repeat long.txt --tokens 8192 --visits 20 > repeat.tsv
cargo run --release --locked --example plain_step -- MODEL-00001-of-00002.gguf resume long.txt --tokens 9000 > resume.tsv
```

`score --chunks` writes the same folder as `score`, so [the fidelity protocol](../../../../benchmarks/qwen4-fidelity.md) can compare the two routes. `score --after-prompt --rows 8` takes the route of a reply: the prompt pass reads each prompt, and passes of 8 rows read the rest. `prompt` prints a line for each prompt and arm. `span` goes from the first command to the end of the last, `busy` is the part of it with a command, and `waiting` is the time in which the host had nothing to encode until experts, routes or n-gram rows came. `GB read` counts experts and n-gram blocks.

`prime` compares how many of the last tokens leave their experts in the store. `64-apart` reads them after the prompt instead of taking them from the pass. Every arm goes on over the text itself, so all of them run the same tokens. With `--cold` it reads only the first text, once, for the one arm of `--prime`, so the store is that of a new process.

The arm `steps` of `prompt` reads the prompt by plain steps, and `no-borrow` leaves the store its slots. The second is for short prompts, because its memory has to fit beside the plan.

`repeat` reads the same prompt many times, ahead of the routes and after them, and counts those of the last 2,048 rows whose bits change. Metal does not see the memory that a kernel reaches by address, so this is the check on the device that commands do not overlap there.

`resume` goes back to [copies](../prefix-reuse.md) inside a prompt, before and after the 2,051 tokens from which rows choose their blocks, and reads the rest anew. It counts the keys, values, state and scores whose bits differ from those of the whole prompt, and fails if there is one. `--cuts` sets the positions, which are multiples of 64.

`ngram_times reads` times the fetch of 2,048 and of 8,192 tokens with the rows in the order of the file and in that of the text, and `reads-busy` does it beside reads of experts.

## Check the draft

[The tests](tests/draft.rs) of the reader, the rounding and the sizes run on every machine. [Those of the run](tests/draft_run.rs) need an Apple M5 Pro and pass over any other device, except the one that compiles the kernels. They use one layer with random weights. One run is compared, with the exact window, with [what dflash.py gives](tests/fixtures/draft/generate.py), and the others with each other and with the host. The real draft is the check that decides:

```sh
cargo run --release --locked --example draft -- record MODEL-00001-of-00002.gguf DRAFT TEXTS CAPTURES OUTPUT
python3 ../../../../benchmarks/compare_drafts.py DFLASH OUTPUT
cargo run --release --locked --example draft -- time MODEL-00001-of-00002.gguf DRAFT TEXTS CAPTURES
```

`DFLASH` is the record that [dflash.py](../../../../benchmarks/dflash.py) writes from the same texts and captures. [The example](examples/draft/main.rs) also prints the largest difference between the odds of the device and those of the host. `time` gives the median of 101 runs for each choice of the kernels, with the guesses that each choice shares with the default, and then each dispatch alone for every choice. It holds fourteen copies of the draft, and its process reached 5.34 GB with ten of them. `record` takes the name of one of these choices after its output.

## Measure the memory plan

[The hold](examples/hold_memory/main.rs) loads the model, allocates every part of the plan, fills the expert store from the file and reads it on the device once a second. It prints the footprint, the memory pressure and the swap, and stops when swap grows or the footprint passes the plan.

```sh
cargo run --release --locked --example hold_memory -- MODEL-00001-of-00002.gguf --context 131072 --seconds 600
```

Its options choose how the store is filled and what the file cache holds before. `--engine 0` writes the slots from the processor, the way that makes swap grow. [The trial](examples/hold_memory/trial.sh) runs the arms of [QWEN4-30](../../../../.agents/investigations/qwen4-30.md).

It takes almost all the memory of the machine. Stop Splash and `lwied` first.

`speculate … --rests 1,60,300,660,300n` reads the process part of the plan on the engine with its draft and the tokenizer: the footprint less the other parts of the plan and the slots of the store, after the load, after the replies and after the rests. A session that read one token is alive during a reading, because the plan has its state. The figure after the replies counts, and the first prompt needs 30,000 tokens or more for it: the plan's whole cache of n-gram rows is taken off, and a short text leaves it partly empty. `buffers beside` is its part in Metal buffers. Each rest passes so many seconds without a command. The memory of the process and the swap are read every five seconds, and four steps before it and eight after it are timed. An `n` leaves out the requests that keep the memory resident, which otherwise go on, or end `LWIE_KEEP_RESIDENT_SECONDS` after the last command.

```sh
cargo run --release --locked --example speculate -- MODEL-00001-of-00002.gguf DRAFT prompts.txt 256 --stream-embedding --stream-draft --rests 1,60,300,660,300n > rests.tsv
```
