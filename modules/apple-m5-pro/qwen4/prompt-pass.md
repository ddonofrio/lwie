# The prompt pass

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

The prompt pass reads many tokens of a prompt at once and leaves a session as if each token had been [a plain step](plain-step.md). [The options and the plan](compute/src/prompt/mod.rs) are portable, [the pass](compute/src/engine/device/prompt.rs) runs on the device, and [its tests](compute/tests/prompt.rs) compare it with the scalar reference and with plain steps on a small made model. [The report](../../../benchmarks/results/qwen4-prompt/README.md) has the fidelity and the times with the real model, and [QWEN4-43](../../../.agents/investigations/qwen4-43.md) the open questions.

## Chunks and groups

A prompt is cut into chunks of up to 2,048 rows, and up to four chunks form a group. Each block runs over all the chunks of a group before the next block starts. So the SSD brings an absent expert once for the group, and a matrix is decoded once for up to 64 rows.

The caller reads a whole prompt this way, and `Engine::prompt_with_answer` gives the best tokens after it. The last block stores the keys and values of every row, and then only the last row goes on through it to the head ([QWEN4-97](../../../.agents/investigations/qwen4-97.md)). Its bits are those that it has when the pass scores every row. A text of one token takes a step.

## A block

One command for each chunk runs everything before the routed experts:

1. The output of the block before enters the streams, and the mix gives the rows of the mixer. Block 1 adds the n-gram rows first.
2. The products of the mixer, for all rows.
3. The recurrent state advances over the rows of the chunk in order, one group of threads for each part of the state. An attention block stores its keys and values, and then each row reads what it sees.
4. The second mix, the router with the choice of eight experts, and the shared expert.
5. The routes are sorted by expert, those of a whole group together.

The experts then run in parts, each over all the rows of the group, in the order of their numbers. The absent experts arrive in that order in rooms of 32. A part has the experts of one room and those of the store up to the last number in it, and one more part has the rest. The experts of a room run in the order of the file, so they take no slot and need no conversion.

A kernel adds the eight outputs of a row in the order of the numbers too. So the bits of a prompt do not depend on what the store holds or on when a read ends, and a request with a seed gives the same reply again. A small group whose rows fit the memory of one chunk runs the experts of the store first, while the host reads the others, and adds all outputs at the end in the same order.

The last block only stores its keys and values, because nothing reads its rows. A pass that has to give scores runs it whole for the groups that need them.

The router reads its rows in FP32, and the matrix units take no such numbers. So `router.metal` splits each weight and each row value into two FP16 values that add up to it within 2^-24, and multiplies three of the four pairs. The sums are in FP32, and the experts are those of sums in f64. The sort runs on 32 threadgroups with eight experts each. [Both together](../../../.agents/investigations/qwen4-77.md) save 5% of the time to the first token at 4,000 tokens.

`router_shared`, on by default, keeps the weights in threadgroup memory, where four SIMD groups with 16 rows each share them, as in Splash's router. It takes [7 to 11 ms off most prompts of 65 to 769 tokens](../../../benchmarks/results/qwen4-prompt-products/README.md#four-simd-groups-that-share-the-weights) against `router_two`, the default before, which writes the weights into the operands of the matrix units once for two sets of 16 rows. `router_two` runs without `router_shared`.

Each of its tiles splits its own rows, and the eight tiles of the same rows run side by side, so that they can find the rows in the cache. That takes [9 ms off a prompt of 4,000 tokens and 49 off one of 32,000](../../../benchmarks/results/qwen4-prompt-products/README.md#rows-that-stay-near-the-matrix-units) and changes no bit.

## Attention

**Past 2,051 tokens** replies keep the fidelity mark after prompts of 8,000 and 32,000 tokens, and so do the prompt's own rows ([report](../../../benchmarks/results/qwen4-long-context/README.md)). A row attends to the whole history up to 2,051 tokens. Past that, [the choice of blocks](attention.md) gives each row a list of 512 blocks of four tokens, for up to 64 rows at a time.

One kernel, [`attention_tile.metal`](compute/src/prompt/attention_tile.metal), then runs for each tile of neighboring rows and each key head. In a turn its eight SIMD groups score a page of 32 tokens each, turn the scores into weights in their registers, and leave the weights in threadgroup memory. Then each adds the values of all eight pages to its 32 dimensions of the output. So no score is stored. A weight is relative to the row's largest score in the first turn, and the rare turn with a much larger one runs again after the sums shrink.

A tile over the whole history has four rows, and the matrix units read the stored codes as they are. Past 2,051 tokens a tile has two rows. The first of them has an even position, wherever the chunk starts, so the bits of a prompt do not depend on its cuts. Their lists are joined first (`shared.metal`), a mask keeps each row to its own blocks, and the lanes load the codes into the operands of the matrix units.

## The three threads

| Thread | Work |
| --- | --- |
| Preparation | Tokens, rotations and n-gram rows of the next group, in one of two sets |
| Reads | The absent experts of the next blocks, in one of three rooms |
| Caller | Encodes the commands, and waits only for the other two |

A room or a set is filled again once the commands that read it have ended. A group with fewer than `Options::ahead_from` rows waits for its routes and reads only the experts that it uses. A larger one uses nearly all of them, so the reads run ahead of the routes. After its first two blocks a smaller group decides again (`Options::probe`): if they lacked so many experts that waiting would take longer, it reads all the absent experts of the later blocks ahead ([QWEN4-83](../../../.agents/investigations/qwen4-83.md)). A prompt of `ahead_from` to `Guess::tokens` tokens decides at the same place the other way round. It has begun to read everything ahead, and if its first blocks lacked few experts it stops. The blocks whose reads have begun run as they are, and the later ones wait for their routes and guess ([QWEN4-102](../../../.agents/investigations/qwen4-102.md)). The bits are the same either way.

**A pass that waits for its routes guesses meanwhile** (`Options::guess`). The router of the next block also runs on the rows that the experts of the present block read, and names most of the experts that it will choose. Once the reads that the present block needs are done, the thread reads the absent ones of those, one after another, into the next room. When the routes are known no other guess begins, so a needed read waits for at most one. The first token comes [12% to 22% sooner on a new text of 24 to 256 tokens](../../../.agents/investigations/qwen4-101.md). A pass that reads more than `Guess::tokens` tokens, 959, makes no guesses.

A pass that reads up to `Few::tokens` tokens takes rooms of 8 experts and not 32, so its experts run after fewer arrivals and less memory leaves the store. Two SIMD groups also share the inputs of the first product of a mix, because its few tiles leave GPU cores idle. The limit counts the tokens that the pass reads, not those of the conversation. The shared product adds in another order, so a row can have other bits than in a longer pass ([QWEN4-82](../../../.agents/investigations/qwen4-82.md)).

A fetch takes its [n-gram rows](ngram.md) in the order of the file, and rows in the same 4,096 bytes cost one read. The cache of the plan holds 57,056 groups of rows and a token uses two, so after a longer prompt it has the rows of its last 28,528 new tokens. Filling it from the last tokens only would leave the same rows and save no read. A chunk of 2,048 random tokens with every row absent takes 143 to 154 ms, because the SSD of the Mac mini gives about 220,000 small reads a second ([the measurement](../../../.agents/investigations/qwen4-88.md)). A thread beside the pass reads them.

**The first group waits for its rows.** Block 1 adds the n-gram rows of every token, and a text that was not read before has them all on the SSD. At 4,000 tokens that costs 0.2 s. Four options hide a part of it, and change no bit:

- `Options::rows_early` starts to read the rows before the pass takes its working memory.
- With `Options::rows_first` a prompt that begins to read everything ahead asks for the experts of the later blocks only once the rows are there.
- `Options::row_readers` lets 96 threads read the rows of a prompt of 512 tokens or more, and not the 48 of a decode step.
- With `Options::lead` the first half of the first group runs six more blocks alone while the rows of the other half arrive, if the group has two chunks.

Together, and with `Options::grow_later` below, they take 40 ms (9.1%) off the first token of a new text of 1,000 tokens and 88 ms (6.0%) off one of 4,000 ([the measurement](../../../.agents/investigations/qwen4-88.md)). `plain_step prompt --cold-rows` drops the cached rows before each visit. Without it the rows of a repeated text are in the cache, and its times leave the wait out.

## Copies of the state

`Engine::prompt_with_copies` also copies the recurrent state and the n-gram history at positions inside the prompt, for [the next prompt that starts alike](prefix-reuse.md). The scan of the state stops there and goes on after the copy. The other work of the chunk stays whole.

## Memory

The working memory of a pass with four chunks of 2,048 rows takes the place of expert slots, with `Options::borrow`. The slots come back empty, and the experts that miss next take them.

With `Options::inside` the pass works in the bytes of those slots. The first 20 chunks of the store are one buffer, which holds what the default options take for any prompt. `Slots::lend` empties as many of them as the prompt needs, and `Slots::take_back` returns them. So no memory comes from the system or goes to it, which costs time for every page ([the measurement](../../../.agents/investigations/qwen4-100.md)). The kernels cannot count on zeros there. The store never gets smaller than these chunks. A plan whose store could come near that size gets none, and neither does a store from `Slots::new`.

Memory past those chunks, or all of it without `inside`, goes back to the system and comes from it again: the store shrinks for the time of the prompt and grows after it. With `Options::grow_later` another thread allocates them while the first pass after the prompt runs, and the pass after that has them. So the first token does not wait about 9 ms for them at 1,000 tokens and 12 to 15 at 4,000. If macOS refuses that memory, the pass that would add it fails, and not the prompt. `Prompt::memory` reports the bytes.

The captured rows for the draft leave with `Prompt::window`, 84 MB for 2,048 tokens. It is at the start of the lent memory. The store goes without those slots until the next pass, so the draft reads the window and drops it before. `Engine::lend` tells that it still has it.

After an error the two helper threads still wait for every command that the pass sent them. Only then does the store grow back.

## What a prompt leaves

- Keys and values, the index keys, and the raw index keys of the open block of four tokens.
- The recurrent state with every row applied. The tape has the last three rows and nothing that waits, so the next step reads its taps from the prompt.
- The last nine value rows of the n-gram convolution, and the last two tokens.
- The captured rows of the last 16 tokens for the next step, and those of the last 2,048 for the draft in `Prompt::window`.
- The store as it was, but for the borrowed slots. With `Options::prime` it also has [the experts of the last tokens](#the-experts-of-the-last-tokens).

### The experts of the last tokens

The first tokens of a reply use many of the experts that the end of the prompt used. `Options::prime` keeps those of the last tokens, and the store then takes them for the ones used last, in the order of plain steps.

Most of them are in a room anyway while the last group runs. Before the experts of each block of that group, the caller waits for the routes and gives slots to the absent experts that the last tokens use. The command that runs a room then also converts those into their slots, so they cost no second read. Only experts of earlier blocks leave, because no command needs them any more, the one used longest ago first. An expert that finds no slot, mostly in the first blocks, is read after the prompt.

This is off: the step after a prompt is no shorter with it, and the first token comes 2 to 4 ms later ([the measurement](../../../.agents/investigations/qwen4-99.md)). `Options::hand_over` off reads all of them after the prompt, as the control.

## Numbers

Each product rounds its operand rows to BF16 and sums in f32. On the small model a row differs from the reference by about 1.5 times as much as a plain step does, measured in the emulator that [the note](../../../.agents/notes/2026-12-24-qwen4-prompt-pass.md) describes. The fidelity gate on the real model decides whether that is enough.

## Forms and their times

`Options::forms` has a switch for each newer form of a kernel, listed in [`Forms`](compute/src/prompt/forms.rs). A new one gets a constant with its own bit and a line in `Forms::NAMES`, and `Forms::BEST` takes it once it wins on whole prompts. The form and the kernel that it replaces stay in one program, so they take turns in one process:

```sh
cargo run --release --example plain_step -- MODEL prompt TEXT --tokens 4000,32000 --arms best,+sort,stages+sort --visits 2
```

`+sort` is the default with that form, `-sort` without it, and `+all` and `-all` have every form or none. The forms can follow any other arm. The arm `stages` ends a command after each stage and prints the time of the device in each, which costs 2% of the whole. So `best` decides, and `stages` shows where the time went.

The rows past 2,051 tokens have more forms. `near_blocks`, on by default, scores the blocks of tokens in the matrix units, and computes the exact score only where the rounding could change the choice ([QWEN4-75](../../../.agents/investigations/qwen4-75.md)). `sifted_blocks`, also on, takes its place with finer scores, and reads only the groups of eight blocks that can hold a chosen one ([QWEN4-95](../../../.agents/investigations/qwen4-95.md)). Without it `near_blocks` runs, with the same bits. `attention_tiles`, on by default, is the kernel in tiles, and without it three kernels store the scores and the weights ([QWEN4-84](../../../.agents/investigations/qwen4-84.md)). With it `pair_lists`, on by default, and `four_lists` say how many rows share a list. No form changes the blocks that a row chooses. The column `blocks a list` has the length of a joined list. `margin` is how far the first token's score is above that of the `next` one, so a small one says that rounding can swap them. This times each step of a chunk alone, without a model:

```sh
cargo run --release --example prompt_attention_time -- 2 0.5 4098 32000 100000 129000
```

The recurrent state has five forms beside the usual one, and [QWEN4-76](../../../.agents/investigations/qwen4-76.md) has their evidence. `state_joined`, the default, takes 16 rows at a time in the matrix units, in two kernels that keep the values and what the rows read out of memory. It takes 99 ms for 4,096 tokens, where `state_sums` takes 232. Its state is as near to exact arithmetic within a unit, 5.0 against 4.2 of 2^-24, and its replies pass the fidelity gate after prompts of 8,000 and 32,000 tokens. `state_sums` and `state_pairs` lay the same operations out so that a thread reads fewer keys, and keep the bits of the walk row by row. Take `state_joined` out to run `state_sums`. `state_blocks` is the default in four kernels. `state_rounded` does the same with keys, values and products in BF16, which halves the bytes. It is the fastest, 88 ms, and stays off because a small loss of fidelity is open ([issue #191](https://github.com/ddonofrio/lwie/issues/191)). This prints how far the state and the last row of each arm are from those of the first:

```sh
cargo run --release --example plain_step -- MODEL compare TEXT --tokens 4000 --arms best-state_joined,best,+state_pairs,+state_blocks,+state_rounded,steps
```

Another program times the state alone, stage by stage, beside Splash's own kernels over the same made rows. It needs the library of Splash's build at `4250b866`, and stops if a form gives other rows:

```sh
cargo run --release --example prompt_state -- --splash SPLASH/src/build/splash.metallib
```

The routed experts have a set of forms with names of their own (`ExpertForm`), which follow an arm after `@`: `best@pair-4` is the default with that one. `-experts` goes back to the first form, and `-grouped` runs any of them over one chunk and not over a whole group. The default is the fastest from 32 to 2,048 rows ([QWEN4-81](../../../.agents/investigations/qwen4-81.md)). With `one_sum`, on by default, the experts of a block that runs in several parts are added once, after the last one ([QWEN4-90](../../../.agents/investigations/qwen4-90.md)). It needs `grouped` or a group whose rows fit those of one chunk. Otherwise the outputs of all the parts have no memory, and each part adds its own. [QWEN4-79](../../../.agents/investigations/qwen4-79.md) lists the names, and a program times the kernels alone beside those of Splash:

```sh
cargo run --release --example prompt_experts -- MODEL ROUTES --forms copied,pair,pair-hold32-step32-once-bf16-advance
```

### The dense products

The products of the mixers, of the shared expert and of the n-gram stage take the fastest form of each matrix (`Selection::ByMatrix`). [QWEN4-74](../../../.agents/investigations/qwen4-74.md) has the evidence, and [a report](../../../benchmarks/results/qwen4-prompt-products/README.md) the times:

| Form | Where | How |
| --- | --- | --- |
| [`staged.metal`](compute/src/prompt/staged.metal) | Quantized matrices | A SIMD group decodes 32 inputs of 32 outputs into threadgroup memory, and the matrix units multiply them by 48 rows that they read from the buffer. In the end the sums meet in threadgroup memory, and each lane stores four neighbors at once. The output matrices of the mixers, Q8_0 with 4,096 inputs, have four such SIMD groups in a threadgroup, and the others one |
| [`held.metal`](compute/src/prompt/held.metal) | BF16 matrices, and up to 256 outputs | The weights of 32 inputs wait in the operands of the matrix units while two sets of 16 rows take them |
| [`product.metal`](compute/src/prompt/product.metal) | Only an arm of the timing program | The first form, with weights and sums in registers |

An arm with the name of a form, such as `held-2-1-subnormal`, gives it to all matrices. Whole tiles read rows past the last one, so the memory of a chunk has rows up to a multiple of 64.

### The mixes

A mix adds the output of the block before to the streams, norms them, multiplies twice, and gates the mean of the streams. Its three forms are the default, and [QWEN4-78](../../../.agents/investigations/qwen4-78.md) has their evidence and the forms that lost:

| Form | What it does | Bits |
| --- | --- | --- |
| `mixes` | Three dispatches and not five. Both products take [`staged.metal`](compute/src/prompt/staged.metal), and the small step after each runs in its kernel: the first gives the low rows and the weights of the streams, and the second the mean of the gated streams | Within the limit of the pass |
| `mixonce` | A block stores its streams once, at the second mix, and the norms add the outputs that wait. Needs `mixes` | Those of `mixes` |
| `mixinject` | [The norm](compute/src/prompt/mix_norm.metal) also computes the weights of the streams, and the first product then has 256 outputs, over held weights. Needs `mixes` | Within the limit of the pass |

`Options::mixes` holds the size of the two products, and `Options::few` what changes for a prompt of few tokens.
