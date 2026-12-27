# The DFlash2 draft

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Investigations [QWEN4-41](../../../.agents/investigations/qwen4-41.md) and [QWEN4-62](../../../.agents/investigations/qwen4-62.md) · [What each draft costs](prediction-block.md) · [How to check it](compute/DEVELOPMENT.md#check-the-draft)

The draft guesses seven tokens in one run, and the target then checks them in one pass. The [scalar form](../../../benchmarks/dflash.py) defines the result. [The run](compute/src/draft/run.rs) and [its kernels](compute/src/draft/kernels.metal) compute it on the device. On the Mac mini a run takes **1.53 ms** ([QWEN4-72](../../../.agents/investigations/qwen4-72.md)) and shares **99.8%** of the odds with the scalar form. It guesses as many tokens a pass.

The supported drafts are `incoai/Qwen4-35B-A3B-DFlash2`, the choice of [issue #89](https://github.com/ddonofrio/lwie/issues/89), and RadixArk's, which has the same layout. The reader refuses a configuration with other formulas or sizes and names the key.

## A run

A run takes the last token of the text, the target's rows of the tokens before it that no earlier run took, a temperature and a cut. The rows are those of blocks 19, 23, 27, 31 and 35, as the next block's mixer reads them.

1. The new rows of the target pass through a projection and become keys and values of each layer. They join a window of 2,048 tokens. This runs beside the first layer, up to its attention.
2. The known token and seven copies of the mask token pass through five layers. Each has attention over the window and the block, and a feed-forward part. A short convolution goes before and after both.
3. The target's head scores the last seven rows. It reads [part of the rows](#fewer-tokens-to-score). Splash takes the first of three ranges that holds the last 64 tokens: 95,744 rows, 148,288 or all, the first two with the 320 special ones ([`DFlashDraft.hpp:316-329`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/DFlashDraft.hpp#L316-L329)).
4. The best 16 tokens of each row are its candidates. The table of rank 256 scores each one after each candidate of the level before, and gives their odds at the temperature of the request. The cut keeps the best candidates up to that share, and 1 keeps all.

The candidates are those of the scalar form in 97.4% of the rows, and the first one in 99.8%. The window in BF16 without its seven oldest tokens changes most of the others. This [costs no tokens a pass](../../../.agents/investigations/qwen4-72.md#results) on the recorded texts. **The check of every form is the tokens a pass, within 0.1% of the scalar form's**, because the target tests every guess. The time a token then chooses among the forms. The exact window (`Window::Fp32`) also shows that the kernels compute the draft: it has to share 99.9% of the odds on average. It has the same candidates in 99.5% of the rows. The rest differ because the matrix units round the head's weights to FP16.

The check that decides is the record of [the example](compute/examples/draft/main.rs) on the real draft, level by level against the scalar form. The device tests use one layer with random weights. One of them compares a run past the end of the window with the scalar form, and the others compare the kernels with each other.

`Draft::encode` adds the run to a command that the caller owns. A prompt only needs step 1, which is `Draft::encode_window`, or `Draft::read_window` for all the rows at once: the device then has the next command before one ends. `Draft::keep` forgets the rows after a position, for [a text that goes back](prefix-reuse.md).

## How the kernels save time

These are the reasons for the design. Each one that has an alternative is an arm of [the measurement](../../../.agents/investigations/qwen4-41.md#results).

- **Fewer dispatches.** A run of five layers has 67 dispatches, and one more with [a list](#fewer-tokens-to-score), in 58 steps that wait for each other. The norm before a part, the convolution after it and the sum with the stream are inside the product between them.
- **4-bit matrices beside the matrix units.** Weights keep the rounding of Splash ([`GgufPreparation.cpp:254`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/GgufPreparation.cpp#L254)). A tile holds the codes of 32 outputs and 64 inputs, then their factors and offsets, so one product reads one span.
- **Two BF16 rows for each FP32 row.** The matrix units take BF16 rows, and a run has eight rows where they take 16. The second eight carry what the first lost in the rounding. Without them 9% of the rows of guesses have other candidates. A product of 8 rows (`remainder: false`) takes 0.04 ms off a run. It lost 0.12% of the tokens a pass, with an interval that includes zero, so it is off.
- **The window in the matrix units.** Eight query heads share a key head, so two rows of the block are one product of 16 queries. The keys lie by slot, and the values by dimension within pages of 32 slots. A head's window has eight parts, one for each threadgroup. The block's own keys and values take the slots of its positions. So in a full window its rows leave out the oldest seven tokens. This is by design: one product and one mask then serve the whole window. This takes 0.39 ms off a run. Int8 takes as long as BF16 and changes more candidates.
- **Eight SIMD groups for 32 outputs, and 32 inputs a step.** Each SIMD group reads its runs of inputs one after the other, so more groups shorten that chain. Gate and up take four, because they already take the time of their bytes. A lane adds the two halves of a sum before it leaves the registers. This halves the memory of a threadgroup, which otherwise had no room for eight.
- **One tile of 32 outputs for each threadgroup** in the products that end with their rows. The convolution weights then have 16 groups for the 16 cores, and not 8.
- **One copy of the head.** The draft reads it in the two parts, [the four high bits of each code first](head.md#skipping-tokens), as the target does. The embedding keeps the order of the file.
- **The best 16 without a sort.** Each group of 32 tokens keeps its best score. The 16 groups with the best ones hold the best 16 tokens.

## Fewer tokens to score

The head is the largest read of a run. In 96% of 8,120 recorded starts, Splash's rule reads 95,744 tokens, which are 161 MB. The other starts read all 417 MB. A guess needs no exact score, because the target tests every guess. So a run may score a short list, and a token that the list lacks costs only a guess.

[The list](compute/src/draft/list.rs) holds the tokens of the request's text and the best 20 that the target gave after each row of a pass, also after refused guesses. A run reads the list and one leading range of the head. It takes the first of these that lacked at most one of the last 32 tokens:

1. The lowest 32,768 IDs and the list, 55 MB and up to 7 MB. IDs follow the order of the vocabulary's merges, so the lowest ones are mostly the frequent ones.
2. The lowest 95,744 IDs and the list.
3. The whole head.

The list is **on when sampling**. At temperature 0 a run reads Splash's ranges until [a score with the target's own best tokens](../../../.agents/investigations/qwen4-62.md#next-step) shows a gain there. `DFlash::new` chooses by the temperature.

Every range has the special tokens. A text that the list does not fit goes back to the larger ranges by itself.

The head keeps the high bits of 32 tokens in one tile, and the bytes of one token lie between those of the others. Reading scattered tokens there would touch many lines for few bytes. So the draft keeps a table of 4,096 rows in the order of the head. The GPU copies the new rows of a cycle beside the first step of the run. When the table is full, the 64 tokens that were seen longest ago make place. A token of the leading range that is also in the table counts once.

The list starts again with each request, so a seed gives the same text whatever ran before.

**The time is measured, and the lost guesses are scored on recorded texts.** On the Mac mini a run takes 1.53 ms with Splash's first range, and 1.09 to 1.14 ms with the lowest 32,768 IDs and up to 4,096 listed tokens. Whole cycles are 0.4 to 0.55 ms shorter. In the [replay](../../../.agents/investigations/qwen4-62.md) the list loses 0.9% of the tokens of a cycle. With the measured times, the replay models 1.4% to 1.7% more tokens a second when sampling. A first range of 16,384 IDs gave the same modeled speed and lost more guesses. Replies on the Mac are too few to show a gain of this size. Other languages and long replies are not covered.

## Memory

| Part | Bytes, five layers |
| --- | ---: |
| Matrices in 4 bits | 150,700,032 |
| The two tables that link guesses, in BF16 | 254,279,680 |
| Norms and convolutions | 422,912 |
| Window of keys and values, in BF16 | 10,485,760 |
| The head's rows of 4,096 listed tokens | 6,881,280 |
| Rows between kernels, and the list | 13,058,816 |
| All | 435,828,480 |

The device held 18,688 bytes more than the plan after a load.

With `stream_draft`, the default of the module, the two tables stay in their file and the draft takes 199,483,136 bytes. [The host](compute/src/draft/links.rs) then does the work of the last kernel after a run: it reads the rows of about 130 tokens, most of them held, and scores the links in 0.04 ms. Its sums round in another order, so a guess can differ and a token of the reply cannot. [The report](../../../benchmarks/results/qwen4-memory/README.md) has the memory and the rate.

Splash plans 406,208,512 bytes, which is close to the first three rows. The memory plan of a load takes the exact figure.
