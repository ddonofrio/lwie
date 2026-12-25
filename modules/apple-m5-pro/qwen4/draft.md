# The DFlash2 draft

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Investigation [QWEN4-41](../../../.agents/investigations/qwen4-41.md) · [What each draft costs](prediction-block.md) · [How to check it](compute/DEVELOPMENT.md#check-the-draft)

The draft guesses seven tokens in one run, and the target then checks them in one pass. The [scalar form](../../../benchmarks/dflash.py) defines the result. [The run](compute/src/draft/run.rs) and [its kernels](compute/src/draft/kernels.metal) compute it on the device. On the Mac mini a run takes **1.53 ms** ([QWEN4-72](../../../.agents/investigations/qwen4-72.md)) and shares **99.8%** of the odds with the scalar form. It guesses as many tokens a pass.

The supported drafts are `incoai/Qwen4-35B-A3B-DFlash2`, the choice of [issue #89](https://github.com/ddonofrio/lwie/issues/89), and RadixArk's, which has the same layout. The reader refuses a configuration with other formulas or sizes and names the key.

## A run

A run takes the last token of the text, the target's rows of the tokens before it that no earlier run took, a temperature and a cut. The rows are those of blocks 19, 23, 27, 31 and 35, as the next block's mixer reads them.

1. The new rows of the target pass through a projection and become keys and values of each layer. They join a window of 2,048 tokens. This runs beside the first layer, up to its attention.
2. The known token and seven copies of the mask token pass through five layers. Each has attention over the window and the block, and a feed-forward part. A short convolution goes before and after both.
3. The target's head scores the last seven rows. While the last 64 tokens lie in the first 95,744 rows or in the 320 special ones, it reads only those. Then come 148,288 rows, and then all. Splash has the same rule ([`DFlashDraft.hpp:316-329`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/DFlashDraft.hpp#L316-L329)).
4. The best 16 tokens of each row are its candidates. The table of rank 256 scores each one after each candidate of the level before, and gives their odds at the temperature of the request. The cut keeps the best candidates up to that share, and 1 keeps all.

The candidates are those of the scalar form in 97.4% of the rows, and the first one in 99.8%. The window in BF16 without its seven oldest tokens changes most of the others. This [costs no tokens a pass](../../../.agents/investigations/qwen4-72.md#results) on the recorded texts. **The check of every form is the tokens a pass, within 0.1% of the scalar form's**, because the target tests every guess. The time a token then chooses among the forms. The exact window (`Window::Fp32`) also shows that the kernels compute the draft: it has to share 99.9% of the odds on average. It has the same candidates in 99.5% of the rows. The rest differ because the matrix units round the head's weights to FP16.

The check that decides is the record of [the example](compute/examples/draft/main.rs) on the real draft, level by level against the scalar form. The device tests use one layer with random weights. One of them compares a run past the end of the window with the scalar form, and the others compare the kernels with each other.

`Draft::encode` adds the run to a command that the caller owns. A prompt only needs step 1, which is `Draft::encode_window`.

## How the kernels save time

These are the reasons for the design. Each one that has an alternative is an arm of [the measurement](../../../.agents/investigations/qwen4-41.md#results).

- **Fewer dispatches.** A run of five layers has 67 dispatches in 58 steps that wait for each other. The norm before a part, the convolution after it and the sum with the stream are inside the product between them.
- **4-bit matrices beside the matrix units.** Weights keep the rounding of Splash ([`GgufPreparation.cpp:254`](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/GgufPreparation.cpp#L254)). A tile holds the codes of 32 outputs and 64 inputs, then their factors and offsets, so one product reads one span.
- **Two BF16 rows for each FP32 row.** The matrix units take BF16 rows, and a run has eight rows where they take 16. The second eight carry what the first lost in the rounding. Without them 9% of the rows of guesses have other candidates. A product of 8 rows (`remainder: false`) takes 0.04 ms off a run. It lost 0.12% of the tokens a pass, with an interval that includes zero, so it is off.
- **The window in the matrix units.** Eight query heads share a key head, so two rows of the block are one product of 16 queries. The keys lie by slot, and the values by dimension within pages of 32 slots. A head's window has eight parts, one for each threadgroup. The block's own keys and values take the slots of its positions. So in a full window its rows leave out the oldest seven tokens. This is by design: one product and one mask then serve the whole window. This takes 0.39 ms off a run. Int8 takes as long as BF16 and changes more candidates.
- **Eight SIMD groups for 32 outputs, and 32 inputs a step.** Each SIMD group reads its runs of inputs one after the other, so more groups shorten that chain. Gate and up take four, because they already take the time of their bytes. A lane adds the two halves of a sum before it leaves the registers. This halves the memory of a threadgroup, which otherwise had no room for eight.
- **One tile of 32 outputs for each threadgroup** in the products that end with their rows. The convolution weights then have 16 groups for the 16 cores, and not 8.
- **One copy of the head.** The draft reads it in the [order of the dense products](dense-products.md), as the target does. The embedding keeps the order of the file.
- **The best 16 without a sort.** Each group of 32 tokens keeps its best score. The 16 groups with the best ones hold the best 16 tokens.

## Memory

| Part | Bytes, five layers |
| --- | ---: |
| Matrices in 4 bits | 150,700,032 |
| The two tables that link guesses, in BF16 | 254,279,680 |
| Norms and convolutions | 422,912 |
| Window of keys and values, in BF16 | 10,485,760 |
| Rows between kernels | 13,026,048 |
| All | 428,914,432 |

The device held 18,688 bytes more than the plan after a load.

Splash plans 406,208,512 bytes, which is close to the first three rows. The memory plan of a load takes the exact figure.
