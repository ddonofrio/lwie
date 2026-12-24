# Attention over int8 keys and values

[Back to the module](README.md) · [QWEN4-34](../../../.agents/investigations/qwen4-34.md) · [Issue #82](https://github.com/ddonofrio/lwie/issues/82)

Every fourth block of the trunk has full attention, ten in all. This note covers how their keys and values are stored and the kernels that read them while a row attends to every token, up to 2,051 of them: 512 complete blocks of four tokens and the three after them. **Nothing here has been timed yet.**

## A pass

| Step of a block | Kernel | Reads | Writes |
| --- | --- | --- | --- |
| Products of queries with gates, keys, values and index keys | Issue #79 | The mixed row | Raw rows in f32 |
| Store | `lwie_attention_store` | The raw rows | Rotated queries, int8 keys and values, the index key of a block of four that a row completes |
| Attend | `lwie_attention` | The queries and the history | The gated rows of the 16 heads |
| Output product, added into the streams | Issue #79 | The gated rows | The streams |

The product of the index queries is needed only past 2,051 tokens, by issue #92.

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

## Several rows in the matrix units

A second form multiplies in the matrix units of the M5 Pro. A group of eight SIMD groups takes 8 or 16 queries of the same key head, from as many rows of the pass, so rows share one read of the history. It scores 256 tokens at a time from the stored int8 keys, keeps a running maximum for the softmax, and multiplies the weights by the int8 values. The history can also be split between several groups, and `lwie_attention_join` adds their parts in a dispatch of its own.

The matrix units take queries and weights in BF16. So this form stays within 5e-3 of the reference and not within 1e-5, and a row of a tree equals the plain step of the same form only.

## Precision

Stored codes have to equal the reference's. So the store kernel is compiled in safe math without fused products, keeps the 16 partial sums of the reference, and uses the correctly rounded division and square root. Attention itself keeps f32 and may add in another order, within 1e-5.

**Index keys are rounded.** The design stores them in BF16, and the reference scores blocks with f32 keys. The two can choose different blocks when scores are close. Issue #92 has to allow for it.
