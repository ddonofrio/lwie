# Attention over int8 keys and values

[Back to the module](README.md) · [QWEN4-34](../../../.agents/investigations/qwen4-34.md) · [Issue #82](https://github.com/ddonofrio/lwie/issues/82)

Every fourth block of the trunk has full attention, ten in all. This note covers how their keys and values are stored and the kernels that read them. A row attends to every token up to 2,051 of them: 512 complete blocks of four tokens and the three after them. [Past that](#past-2051-tokens) it chooses 512 blocks, and **that has not been timed yet**. At 1,000 tokens the ten blocks take 0.25 ms at 1 to 4 rows and 0.28 ms at 8 ([times](#times)).

## A pass

| Step of a block | Kernel | Reads | Writes |
| --- | --- | --- | --- |
| Products of queries with gates, keys, values and index keys | Issue #79 | The mixed row | Raw rows in f32 |
| Store | `lwie_attention_store` | The raw rows | Rotated queries, int8 keys and values, the index key of a block of four that a row completes |
| Attend | `lwie_attention`, or `lwie_attention_units` with `lwie_attention_join` | The queries and the history | The gated rows of the 16 heads |
| Output product, added into the streams | Issue #79 | The gated rows | The streams |

The product of the index queries is needed only past 2,051 tokens.

`lwie_attention_keep` runs once for all ten blocks when the host knows which rows stay, in the draft command. It moves their keys and values to their positions, and keeps their index keys. A plain step needs it too, for the index keys. It moves nothing there.

## Storage

An extent holds 4,096 tokens of the ten blocks in 45,219,840 bytes. A block's part of it is 4,521,984 bytes, 1,104 for each token:

| Part | Order | Bytes |
| --- | --- | ---: |
| Key codes, int8 | key head, token, dimension | 2,097,152 |
| Value codes, int8 | key head, block of four tokens, dimension, token | 2,097,152 |
| Key scales, f32 | key head, token | 32,768 |
| Value scales, f32 | key head, token | 32,768 |
| Index keys, BF16 | block of four tokens, dimension | 262,144 |

A score needs all the dimensions of one token, and a sum of values needs one dimension of many tokens. Each part is in the order of its reader.

**The values of the first 2,080 tokens lie twice.** Past 2,051 tokens a row chooses blocks of four, and with the values in fours it reads only cache lines that it uses whole. A row that attends to every token reads pages of 32 straight into the matrix units, and only the first 2,051 tokens are ever read so. Those pages take 10,649,600 bytes for a sequence, six expert slots. [QWEN4-75](../../../.agents/investigations/qwen4-75.md) has the times: values in fours take 27% to 28% off the attention of a prompt chunk at 32,000 and 129,000 tokens, and change nothing at 4,098.

Beside the extents and the pages, a sequence holds 160 KB: the raw index keys and index keys of the last pass, the raw index keys of the open block of four, and the rotations of 64 positions, which the host computes in f64 as the reference does.

## Rows of a tree

The rows of a pass store their keys and values after the committed tokens, in the order of the rows. A row carries its path, four bits for the row at each depth. A token at or past the committed ones is looked up in the path, and the others are read in place.

A step divides its work by the position of a token and never by the shape of the pass. So a row of a tree gives the same bits as a plain step at its place, as long as both run in the same form. The forms in registers for one and for two heads give the same bits too.

## Three forms

`Form::new` chooses by the number of rows and the longest path:

| Rows | Tokens | Form |
| --- | --- | --- |
| 1 | Up to 950 | Registers, one query head for each group |
| 2 | Up to 95 | Registers, one query head for each group |
| 2 | Up to 790 | Registers, two query heads for each group |
| 3 | Up to 340 | Registers, two query heads for each group |
| 4 | Up to 300 | Registers, two query heads for each group |
| The others | | Matrix units |

The matrix units take one part for each 256 tokens, rounded up to a power of two. Up to 4 rows take at most 8 parts, 5 to 12 at most 4, and more rows at most 2.

[The sweep](#where-the-forms-cross) of eleven histories gives these limits. Between two histories they are read from a straight line.

**Registers.** A group of 1,024 threads computes one or two query heads from the scores to the gated row, in three phases:

1. Each SIMD group scores whole pages, one token for each lane. The highest score of all is subtracted before the exponential, as in the reference.
2. The weights go to threadgroup memory, already multiplied by the scale of their value.
3. Each lane sums eight tokens of every page for one dimension.

It needs no dispatch that joins parts, but every group reads the history again. A GPU that refuses 1,024 threads for this kernel, as the virtual one of the CI does with its limit of 896, gets groups of 512 or 256. The attention to every token and the one to chosen blocks take the same size, so a GPU that refuses it for either gets the smaller groups in both.

**Matrix units.** A group of eight SIMD groups takes 16 queries of the same key head, from two rows of the pass, so they share one read of the history. It scores 256 tokens at a time straight from the stored int8 keys, keeps a running maximum for the softmax, and multiplies the weights by the int8 values. Several groups share a longer history, each with a part of it, and `lwie_attention_join` adds the parts in a dispatch of its own. There are enough parts for each to read its tokens at once, up to 8, and no more than 16 groups for a key head. That rule gives the fastest number of parts at every length and number of rows that was timed.

Splash also computes parts of the history and joins them. Its groups always hold 32 query heads (`runtime/metal/kernels/common/paged_attention_tile.h` 24-28 at [`4250b866`](https://github.com/incoai/splash/tree/4250b8664936b2cfb21d556bea517c9dfe1961a8)).

## Times

GPU time of the ten blocks in ms, store and attention in a chain, on Apple M5 Pro. Medians of 12 visits, history not in the caches. **Bold** is the form that `Form::new` takes.

| Tokens | Rows | Registers, 1 head | Registers, 2 heads | Units, 1 part | 2 parts | 4 parts | 8 parts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 1 | **0.119** | 0.131 | 0.158 | 0.189 | 0.203 | 0.236 |
| 100 | 2 | 0.134 | **0.134** | 0.169 | 0.196 | 0.211 | 0.244 |
| 100 | 4 | 0.190 | **0.151** | 0.171 | 0.199 | 0.212 | 0.251 |
| 100 | 8 | 0.310 | 0.239 | **0.184** | 0.210 | 0.230 | 0.271 |
| 100 | 16 | 0.526 | 0.387 | **0.188** | 0.223 | 0.267 | - |
| 1,000 | 1 | **0.249** | 0.283 | 0.419 | 0.304 | 0.246 | 0.261 |
| 1,000 | 2 | 0.408 | 0.284 | 0.432 | 0.311 | **0.252** | 0.269 |
| 1,000 | 4 | 0.714 | 0.485 | 0.432 | 0.313 | **0.253** | 0.278 |
| 1,000 | 8 | 1.358 | 0.856 | 0.445 | 0.324 | **0.279** | 0.335 |
| 1,000 | 16 | 2.624 | 1.560 | 0.447 | **0.352** | 0.372 | - |
| 2,000 | 1 | 0.413 | 0.477 | 0.741 | 0.467 | 0.332 | **0.296** |
| 2,000 | 2 | 0.717 | 0.476 | 0.751 | 0.472 | 0.338 | **0.304** |
| 2,000 | 4 | 1.284 | 0.861 | 0.744 | 0.472 | 0.338 | **0.315** |
| 2,000 | 8 | 2.398 | 1.540 | 0.756 | 0.482 | **0.374** | 0.427 |
| 2,000 | 16 | 4.591 | 2.867 | 0.759 | **0.533** | 0.555 | - |

### Where the forms cross

Two runs of 6 rounds each on 25 December 2026, 11 histories from 64 to 2,000 tokens. The runs agree within 0.004 ms on every difference here, and so do the two copies of the first arm. Each cell is registers minus the best form in the matrix units, so a positive one means that the units win.

| Rows | 192 | 256 | 384 | 512 | 768 | 1,000 | 1,280 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | -0.042 | -0.063 | -0.058 | -0.051 | -0.021 | +0.006 | +0.022 |
| 2 | -0.039 | -0.054 | -0.048 | -0.039 | -0.004 | +0.034 | +0.053 |
| 3 | -0.014 | -0.015 | +0.008 | +0.047 | +0.128 | +0.222 | +0.288 |
| 4 | -0.007 | -0.011 | +0.016 | +0.049 | +0.137 | +0.227 | +0.297 |

At 2 rows and 64 tokens one head for each group beats two by 0.003 ms, and at 128 tokens two win by 0.002. From 6 rows on the units win at every history. With 12 rows, 4 parts win over 2 from 512 tokens on, by 0.016 ms there and by 0.042 at 2,000. With 16 rows 2 parts win at every history from 256 tokens on. With 6 rows 8 parts win over 4 only at 1,280 tokens, by 0.004 ms, and lose 0.018 at 2,000, so 4 stay.

The store alone is 0.036 ms at 1 to 3 rows, 0.054 at 8 and 0.059 at 16. `lwie_attention_keep` takes 0.005 ms at one row, 0.018 at 8 and 0.031 at 16. An empty command takes 0.002.

Splash's attention took 0.28 ms at one row and 0.31 at 8 ([PR #72](https://github.com/ddonofrio/lwie/pull/72)), at about 1,000 tokens, with each dispatch by itself. The two were not timed side by side.

## Precision

Stored codes have to equal the reference's, and they do in every block of the real model. So the store kernel is compiled in safe math without fused products, keeps the 16 partial sums of the reference, and uses the correctly rounded division and square root.

**In registers** the attention keeps f32 and may add in another order. The limit is 1e-5 for the root mean square of the errors and 1e-4 for the largest one, because the f32 reference has errors of its own. Against rows computed in f64, over 2,040 tokens of the real model:

| Over the root mean square of the row, ten blocks | Kernel | f32 reference |
| --- | ---: | ---: |
| Root mean square of the errors | 1.5e-7 to 3.2e-7 | 5.0e-7 to 7.3e-7 |
| Largest error | 4.2e-5 | 1.2e-4 |

The kernel is the closer of the two, and its errors lean to no side. Safe math and the exact exponential change nothing.

**In the matrix units** queries and weights are in BF16. The root mean square of the errors has to stay within 5e-3, and each value within what that rounding can move it. On the real model it is at most 1.7e-3, and no value uses more than 8% of its own bound. A row of a tree in this form can differ from a plain step in registers by as much. The sum of the weights, which divides the result, is in f32, while the weights that multiply the values are rounded to BF16. So the two do not match exactly, and the bound allows for it.

**Index keys are rounded.** The design stores them in BF16, and the reference scores blocks with f32 keys. The two can choose different blocks when scores are close. The reference's mode `Int8Bf16` rounds them too, and the choice is compared with that mode.

## Past 2,051 tokens

[QWEN4-44](../../../.agents/investigations/qwen4-44.md) · [Issue #92](https://github.com/ddonofrio/lwie/issues/92)

A pass takes this way when one of its rows sees more than 2,051 tokens.

**Not measured yet with the real model:** the fidelity of its predictions past 2,051 tokens, the memory of the whole engine at a full context, and the time of its passes there. The tests that hold these passes to the scalar reference use a small made model. [QWEN4-44](../../../.agents/investigations/qwen4-44.md) holds the open measurements.

| Step of a block | Kernel | Waits for |
| --- | --- | --- |
| Store, as above | `lwie_attention_store` | The products |
| Score: the positive part of query times key, summed over the four index heads | `lwie_choice_score` | The products. It runs beside the store |
| Choose the best 512 complete blocks, the earlier one first among equals | `lwie_choice_select` | The scores |
| Attend to them and to the tokens after the last complete block | `lwie_attention` with `CHOSEN` | The store and the choice |

So a block has one more wait than in a short context. The scores need no step before them because each group norms and rotates the queries it uses, and another kernel, `lwie_choice_score_own`, pools and scores the keys of the blocks that the pass itself completes. The store computes those keys again for the extents.

**The scores have the bits of the reference.** Two scores that differ in their last bit can change places, so another order of sums can change the choice. The kernel keeps the 16 partial sums and rounds each product. A lane computes one of those sums, so it holds only its eighth of the queries, in registers, and half a SIMD group reads one key. The 16 sums of a score then go through the memory of the group to one lane, which adds them in order. A SIMD group scores for two rows, or for one when the number of rows is odd ([QWEN4-64](../../../.agents/investigations/qwen4-64.md)). At 32,000 tokens the scores of the ten blocks take 0.11 ms at 1 row and 0.59 at 8, against 0.46 and 3.09 when a lane held a whole key and read the queries from the memory of its group.

**The choice counts, it does not sort.** A score is never negative, so its bits order as the scores do. One group of 1,024 threads, or fewer where the GPU refuses them, counts a row's scores in 4,096 bins, goes on inside the bin of the 512th score, and needs at most three turns. The list holds the blocks in the order of the text.

**The attention counts places in the list, not positions.** So a row whose list holds every block gives the bits of the short form in registers, and a row of a tree gives those of its plain step.

**A second form in the matrix units.** Each row has a list of its own, so a group of `lwie_attention_chosen` takes the eight query heads of one row that share a key head, and a part of the list. It copies the keys of 16 blocks into threadgroup memory, scores them, copies their values to the same place and adds them. Queries and weights are in BF16, as in the short form. Nothing depends on the other rows, so a row of a tree has the bits of its plain step when both take as many parts. The number of parts follows the rows and the tokens of a pass, so by default the two can differ within the rounding of BF16, as in the short form. Past 2,051 tokens a plain step runs in registers and a tree of three rows or more in the matrix units, so there they no longer share bits. Only `Kernels::always` promises equal bits: it keeps one form for every pass. Two rows that share most of their blocks could read them once, as Splash's do. How many they share is not measured.

**Extents by address.** A full context has 32 extents, more than a kernel can bind. The kernels of this way read their addresses from a list. Metal does not see such reads. The store and the scores bind the raw index keys that `lwie_attention_keep` writes, so their command waits for the one before. What stores a prompt's keys has to write them too. A command does not keep those extents alive either, so the cache has to outlive it.

**Room.** The scores take 64 bytes for each block of four tokens, 2.1 MB at 131,072 tokens, and the lists 67 KB. All ten blocks share them. A prompt takes up to 64 rows at a time and four times the room for scores. [The memory plan](compute/README.md#memory-plan) has a part for them.

**The order of the values.** A page of 32 tokens holds the values of one dimension together. That suits a row that reads every token. A chosen block is four tokens of a page, and its values lie in every eighth part of the page's lines. Values that lie together by fours have no verdict: their times are withdrawn with those below, because the chosen blocks lay together there. The kernels do not have that order now.

**The short form keeps its own reads.** It reads whole pages of committed values, and the long form reads four tokens at a time. It also takes the addresses of its one extent once. With the address computed at each read, as the long form has to, the attention alone took 2% longer at 1 and 2 rows and 1,000 tokens (0.2118 ms against 0.2078 at one row). With its own lines it is level with the kernel before the choice: 0.248 ms against 0.249 to 0.250 at one row, store included.

**Which form.** **The times below are withdrawn** and are measured again. The history of the timing had no index keys, so every row attended to the first 512 blocks, which lie together in memory. `Form::new` still takes the form that was fastest there for the rows of the pass.

| Rows | Form | 4,000 tokens | One head in registers | 32,000 tokens | One head in registers |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Registers, one query head for each group | 0.664 | 0.664 | 1.117 | 1.117 |
| 2 | Registers, two query heads for each group | 0.774 | 1.204 | 1.568 | 1.993 |
| 3 | Matrix units, 8 parts | 0.919 | 1.719 | 2.061 | 2.850 |
| 4 | Matrix units, 8 parts | 1.000 | 2.221 | 2.473 | 3.692 |
| 6 | Matrix units, 4 parts | 1.432 | 3.250 | 3.680 | 5.493 |
| 8 | Matrix units, 4 parts | 1.619 | 4.258 | 4.548 | 7.185 |
| 12 | Matrix units, 2 parts | 2.377 | 6.103 | 6.769 | 10.593 |
| 16 | Matrix units, 2 parts | 2.704 | 7.966 | 8.620 | 13.841 |

GPU time of the ten blocks in ms, store, choice and attention in a chain, on Apple M5 Pro with macOS 27.2.1 on 25 December 2026, 4 rounds on synthetic histories. Five rows were not timed and take 4 parts. The scores cost most of it at 32,000 tokens, and their time stands: without the attention it leaves 0.59 ms at 1 row, 1.73 at 4 and 3.35 at 8, store included.

The figures hold the first form of the scores. The one of [QWEN4-64](../../../.agents/investigations/qwen4-64.md) takes 0.34, 1.29 and 2.50 ms off those three rows. The order of the attention's forms does not depend on it.

**These figures come from equal scores.** The timing program left every stored index key at zero, so every row attended to the first 512 blocks, which lie together in memory. With real scores the blocks lie apart, and the selection meets other bins. The program is corrected, and the times have to be taken again. The ones up to 2,051 tokens choose nothing and stand.

### Memory from the experts

Keys and values and the expert store share one amount of memory. [The engine](compute/src/engine/room.rs) counts the extents that all its sessions hold and gives the store what is left.

- **A text that grows.** Before a pass needs a new extent, the store gives back chunks of 32 slots until the extent fits. An extent takes the room of 26 or 27 experts, so some extents need no change. The store has at most 31 slots less than the plan allows.
- **A text that ends.** Dropping its session gives the extents back. The next pass of another session then grows the store, if a whole chunk or more fits. The new slots are empty until experts miss.
- **A prompt.** `Engine::make_room` takes the length of the whole prompt, so the store shrinks once and not in every extent.
- **Several sessions** share the context. A pass that would take them past 131,072 tokens together is refused, and its session stays as it was.

### A conversation that starts again

The engine gives each conversation a cache of its own, and every pass waits for its commands. So the first rule below holds there without more care.

The rotations of the last 64 positions and the raw keys of the open block of four belong to the end of the sequence.

- **A shorter or a new conversation in the same cache** writes rotations over places that a running pass can still read. Wait for the last command first.
- **Going back to a token inside a block of four** leaves the raw keys of other tokens in that block. Go back to a multiple of four and run the tokens after it again. The index keys of the blocks before it stay right.
