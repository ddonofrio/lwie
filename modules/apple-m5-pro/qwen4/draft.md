# The DFlash2 draft

[Back to the module](README.md) · Investigations [QWEN4-41](../../../.agents/investigations/qwen4-41.md) and [QWEN4-62](../../../.agents/investigations/qwen4-62.md) · [What each draft costs](prediction-block.md) · [How to check it](compute/DEVELOPMENT.md#check-the-draft)

The draft guesses seven tokens in one run, and the target then checks them in one pass. The [scalar form](../../../benchmarks/dflash.py) defines the result. [The run](compute/src/draft/run.rs) and [its kernels](compute/src/draft/kernels.metal) compute it on the device. On the Mac mini a run takes **1.975 ms** and shares **99.97%** of the odds with the scalar form ([results](../../../.agents/investigations/qwen4-41.md#results)).

The supported drafts are `incoai/Qwen4-35B-A3B-DFlash2`, the choice of [issue #89](https://github.com/ddonofrio/lwie/issues/89), and RadixArk's, which has the same layout. The reader refuses a configuration with other formulas or sizes and names the key.

## A run

A run takes the last token of the text, the target's rows of the tokens before it that no earlier run took, a temperature and a cut. The rows are those of blocks 19, 23, 27, 31 and 35, as the next block's mixer reads them.

1. The new rows of the target pass through a projection and become keys and values of each layer. They join a window of 2,048 tokens. This runs beside the first layer, up to its attention.
2. The known token and seven copies of the mask token pass through five layers. Each has attention over the window and the block, and a feed-forward part. A short convolution goes before and after both.
3. The target's head scores the last seven rows. It reads [part of the rows](#fewer-tokens-to-score). Splash takes the first of three ranges that holds the last 64 tokens: 95,744 rows, 148,288 or all, the first two with the 320 special ones ([`DFlashDraft.hpp:316-329`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/DFlashDraft.hpp#L316-L329)).
4. The best 16 tokens of each row are its candidates. The table of rank 256 scores each one after each candidate of the level before, and gives their odds at the temperature of the request. The cut keeps the best candidates up to that share, and 1 keeps all.

The candidates are those of the scalar form in 99.5% of the rows. In the others the last one differs, because the matrix units round the head's weights to FP16. This [costs no guess](../../../.agents/investigations/qwen4-41.md#results) on the recorded texts.

The check that decides is the record of [the example](compute/examples/draft/main.rs) on the real draft, level by level against the scalar form. The device tests use one layer with random weights. One of them compares a run past the end of the window with the scalar form, and the others compare the kernels with each other.

`Draft::encode` adds the run to a command that the caller owns. A prompt only needs step 1, which is `Draft::encode_window`. `Draft::keep` forgets the rows after a position, for [a text that goes back](prefix-reuse.md).

## How the kernels save time

These are the reasons for the design. Each one that has an alternative is an arm of [the measurement](../../../.agents/investigations/qwen4-41.md#results).

- **Fewer dispatches.** A run of five layers has 63 dispatches in 54 steps that wait for each other. The norm before a part, the convolution after it and the sum with the stream are inside the product between them.
- **4-bit matrices beside the matrix units.** Weights keep the rounding of Splash ([`GgufPreparation.cpp:254`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/GgufPreparation.cpp#L254)). A tile holds the codes of 32 outputs and 64 inputs, then their factors and offsets, so one product reads one span.
- **Two BF16 rows for each FP32 row.** The matrix units take BF16 rows, and a run has eight rows where they take 16. The second eight carry what the first lost in the rounding. They take no time, and without them 9% of the rows of guesses have other candidates.
- **Four SIMD groups for 32 outputs, and 32 inputs a step.** Each shortens the run by 10%, and both by 14%.
- **One copy of the head.** The draft reads it in the [order of the dense products](dense-products.md), as the target does. The embedding keeps the order of the file.
- **The best 16 without a sort.** Each group of 32 tokens keeps its best score. The 16 groups with the best ones hold the best 16 tokens.

## Fewer tokens to score

The head is the largest read of a run. In 96% of 8,120 recorded starts, Splash's rule reads 95,744 tokens, which are 161 MB. The other starts read all 417 MB. A guess needs no exact score, because the target tests every guess. So a run may score a short list, and a token that the list lacks costs only a guess.

[The list](compute/src/draft/list.rs) holds the tokens of the request's text and the best 20 that the target gave after each row of a pass, also after refused guesses. A run reads the list and one leading range of the head. It takes the first of these that lacked at most one of the last 32 tokens:

1. The lowest 16,384 IDs and the list, 28 MB and up to 7 MB. IDs follow the order of the vocabulary's merges, so the lowest ones are mostly the frequent ones.
2. The lowest 95,744 IDs and the list.
3. The whole head.

The list is **off by default** until it is timed: `DFlash::with_list` uses it, and `DFlash::new` reads Splash's ranges.

Every range has the special tokens. A text that the list does not fit goes back to the larger ranges by itself.

The head keeps 32 tokens in one tile, and the bytes of one token lie between those of the others. Reading scattered tokens there would touch many lines for few bytes. So the draft keeps a table of 4,096 rows in the order of the head. The GPU copies the new rows of a cycle beside the first step of the run. When the table is full, the 64 tokens that were seen longest ago make place. A token of the leading range that is also in the table counts once.

The list starts again with each request, so a seed gives the same text whatever ran before.

**The gain is modeled and not measured.** The [replay](https://github.com/ddonofrio/lwie/issues/141#issuecomment-8047672732) of eight English replies gives 2.1% more tokens a second when sampling (1.7% to 2.6%) and 1.3% at temperature 0 (0.2% to 2.2%). It takes 1.79 ms for the whole head, a time of another kernel. Lists without a leading range lose. The tokens of the text alone keep 76% of the good guesses. Other languages and long replies are not covered.

## Memory

| Part | Bytes, five layers |
| --- | ---: |
| Matrices in 4 bits | 150,700,032 |
| The two tables that link guesses, in BF16 | 254,279,680 |
| Norms and convolutions | 422,912 |
| Window of keys and values, in FP32 | 20,971,520 |
| The head's rows of 4,096 listed tokens | 6,881,280 |
| Rows between kernels, and the list | 13,026,048 |
| All | 446,281,472 |

The device holds 439,386,112 bytes of them after a load.

Splash plans 406,208,512 bytes, which is close to the first three rows. The memory plan of a load takes the exact figure. The window in FP16 would take 10,485,760 bytes less. It saves no time and changes some of the last candidates, so it stays in FP32.
