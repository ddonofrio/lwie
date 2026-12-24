# Attention over int8 keys and values

[Back to the module](README.md) · [QWEN4-34](../../../.agents/investigations/qwen4-34.md) · [Issue #82](https://github.com/ddonofrio/lwie/issues/82)

Every fourth block of the trunk has full attention, ten in all. This note covers how their keys and values are stored and the kernels that read them. A row attends to every token up to 2,051 of them: 512 complete blocks of four tokens and the three after them. [Past that](#past-2051-tokens) it chooses 512 blocks. **Nothing here has been timed yet.**

## A pass

| Step of a block | Kernel | Reads | Writes |
| --- | --- | --- | --- |
| Products of queries with gates, keys, values and index keys | Issue #79 | The mixed row | Raw rows in f32 |
| Store | `lwie_attention_store` | The raw rows | Rotated queries, int8 keys and values, the index key of a block of four that a row completes |
| Attend | `lwie_attention` | The queries and the history | The gated rows of the 16 heads |
| Output product, added into the streams | Issue #79 | The gated rows | The streams |

The product of the index queries is needed only past 2,051 tokens.

`lwie_attention_keep` runs once for all ten blocks when the host knows which rows stay, in the draft command. It moves their keys and values to their positions, and keeps their index keys. A plain step needs it too, for the index keys. It moves nothing there.

## Storage

An extent holds 4,096 tokens of the ten blocks in 45,219,840 bytes. A block's part of it is 4,521,984 bytes, 1,104 for each token:

| Part | Order | Bytes |
| --- | --- | ---: |
| Key codes, int8 | key head, token, dimension | 2,097,152 |
| Value codes, int8 | key head, page of 32 tokens, dimension, token | 2,097,152 |
| Key scales, f32 | key head, token | 32,768 |
| Value scales, f32 | key head, token | 32,768 |
| Index keys, BF16 | block of four tokens, dimension | 262,144 |

A score needs all the dimensions of one token, and a sum of values needs one dimension of many tokens. Each part is in the order of its reader.

Beside the extents, a sequence holds 160 KB: the raw index keys and index keys of the last pass, the raw index keys of the open block of four, and the rotations of 64 positions, which the host computes in f64 as the reference does.

## Rows of a tree

The rows of a pass store their keys and values after the committed tokens, in the order of the rows. A row carries its path, four bits for the row at each depth. A token at or past the committed ones is looked up in the path, and the others are read in place.

A step divides its work by the position of a token and never by the shape of the pass. So a row of a tree does the same operations in the same order as a plain step at its place, and gives the same bits.

## One group for one query head

A group of 1,024 threads computes one query head from the scores to the gated row, in three phases:

1. Each SIMD group scores whole pages, one token for each lane. The highest score of all is subtracted before the exponential, as in the reference.
2. The weights go to threadgroup memory, already multiplied by the scale of their value.
3. Each lane sums eight tokens of every page for one dimension.

Splash computes eight query heads together over a part of the history, and a second dispatch joins the parts (`runtime/metal/kernels/common/paged_attention_tile.h` 24-28 at [`4250b866`](https://github.com/incoai/splash/tree/4250b8664936b2cfb21d556bea517c9dfe1961a8)). It reads the history fewer times and needs one more dispatch and one more wait in each block. The source can also put two heads in a group and use smaller groups. A GPU that refuses 1,024 threads for this kernel, as the virtual one of the CI does with its limit of 896, gets groups of 512 or 256. The [timing](compute/DEVELOPMENT.md#time-the-attention) compares the forms.

## Precision

Stored codes have to equal the reference's. So the store kernel is compiled in safe math without fused products, keeps the 16 partial sums of the reference, and uses the correctly rounded division and square root. Attention itself keeps f32 and may add in another order, within 1e-5.

**Index keys are rounded.** The design stores them in BF16, and the reference scores blocks with f32 keys. The two can choose different blocks when scores are close. The reference's mode `Int8Bf16` rounds them too, and the choice is compared with that mode.

## Past 2,051 tokens

[QWEN4-44](../../../.agents/investigations/qwen4-44.md) · [Issue #92](https://github.com/ddonofrio/lwie/issues/92)

A pass takes this way when one of its rows sees more than 2,051 tokens.

| Step of a block | Kernel | Waits for |
| --- | --- | --- |
| Store, as above | `lwie_attention_store` | The products |
| Score: the positive part of query times key, summed over the four index heads | `lwie_choice_score` | The products. It runs beside the store |
| Choose the best 512 complete blocks, the earlier one first among equals | `lwie_choice_select` | The scores |
| Attend to them and to the tokens after the last complete block | `lwie_attention` with `CHOSEN` | The store and the choice |

So a block has one more wait than in a short context. The scores need no step before them because each group norms and rotates the queries it uses, and one group pools the keys of the blocks that the pass itself completes. The store computes those keys again for the extents.

**The scores have the bits of the reference.** Two scores that differ in their last bit can change places, so another order of sums can change the choice. The kernel keeps the 16 partial sums and rounds each product. One lane holds one key in registers and scores it for eight rows.

**The choice counts, it does not sort.** A score is never negative, so its bits order as the scores do. One group of 1,024 threads, or fewer where the GPU refuses them, counts a row's scores in 4,096 bins, goes on inside the bin of the 512th score, and needs at most three turns. The list holds the blocks in the order of the text.

**The attention counts places in the list, not positions.** So a row whose list holds every block gives the bits of the short form, and a row of a tree gives those of its plain step.

**Extents by address.** A full context has 32 extents, more than a kernel can bind. The kernels of this way read their addresses from a list. Metal does not see such reads. The store and the scores bind the raw index keys that `lwie_attention_keep` writes, so their command waits for the one before. What stores a prompt's keys has to write them too. A command does not keep those extents alive either, so the cache has to outlive it.

**Room.** The scores take 64 bytes for each block of four tokens, 2.1 MB at 131,072 tokens, and the lists 67 KB. All ten blocks share them. A prompt takes up to 64 rows at a time and four times the room for scores. [The memory plan](compute/README.md#memory-plan) has a part for them.

**The order of the values.** A page of 32 tokens holds the values of one dimension together. That suits a row that reads every token. A chosen block is four tokens of a page, and its values lie in every eighth part of the page's lines. With `RUN` at 4 they lie together. The timing compares both. The order is that of the stored bytes, so one has to serve short and long contexts.

**The short form keeps its own read.** It reads whole pages of committed values, and the long form reads four tokens at a time. The macro `FOURS` gives the short form the other read, for the timing.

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
