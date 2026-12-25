# QWEN4-44 · What does a pass pay to choose 512 blocks in a long context?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, ten attention blocks, 1 to 16 rows, 2,052 to 131,072 tokens · **Opened.** 2026-12-24

## Reason

[Issue #92](https://github.com/ddonofrio/lwie/issues/92) adds long contexts to the first Qwen4 version. This entry covers the choice of blocks and the attention over them. It also covers the memory that the expert store hands to keys and values.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's cycle with 8 rows takes about 4 ms more at 100,000 tokens than in a short context, 1.3 of them in attention and its index ([PR #72](https://github.com/ddonofrio/lwie/pull/72)) |
| Mechanism | The scores read every index key once for each eight rows, 256 bytes for each block of four tokens. They need nothing that the store of the same block writes, so they run beside it and a block has one more wait than in a short context. Competing explanation: the exact order of sums forbids fused products and the matrix units, and the arithmetic costs more than the reads |
| Prediction | Store, scores, choice and attention of the ten blocks at 100,000 tokens and 8 rows take less than 1.3 ms more than at 2,000 tokens. Values stored in runs of four tokens beat runs of 32 once the chosen blocks lie apart, because a chosen block then reads 1 KB of values for a key head and not up to 8 |
| Limit of the gain | Splash's 1.3 ms at 8 rows and 100,000 tokens |
| Control | The first arm, run twice in every round. Splash's figure is an outside reference and not a paired control |
| Inputs | A synthetic history of 1,000 and 2,000 tokens for the short form, and of 4,000, 8,000, 32,000, 100,000 and 131,000 for the choice. The spread of the chosen blocks is synthetic too, and it sets how far apart the attention reads |
| Invariants | The chosen blocks equal those of the reference with BF16 index keys exactly. Outputs within 1e-5 of it. A row of a tree has the bits of the plain step for its path |
| Falsifier | 1.3 ms or more on top of the short context |
| Measurement | [The timing](../../modules/apple-m5-pro/qwen4/compute/examples/attention_time.rs) with histories as arguments: all parts in a chain, and each part alone |
| Decision | The form that wins at each number of rows is used there, if the difference passes five times the noise and all rounds agree. The layout of the values has to win or tie at every history, because it is one for a sequence. The short form reads values in fours only if that does not lose to its reads of whole pages |

**If the scores cost most of it.** The matrix units can score with rounded queries, and the exact kernel then scores again only the blocks whose place the rounding leaves open. That keeps the exact choice. It is the next arm, and also the first one for prompts, where every row of a chunk scores the whole history.

## Evidence

- Code: [the choice](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice.metal), [its Rust side](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice.rs) and [the attention](../../modules/apple-m5-pro/qwen4/compute/src/attention.metal)
- Tests: [on synthetic keys](../../modules/apple-m5-pro/qwen4/compute/tests/choice.rs), [on the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/attention.rs) and [the BF16 mode of the reference](../../modules/apple-m5-pro/qwen4/compute/tests/reference.rs)
- [The note](../../modules/apple-m5-pro/qwen4/attention.md#past-2051-tokens) with the design
- **Missing.** On the Mac mini: the test of a full context, the check on the real model, the count of choices that BF16 changes there, and the times at 100,000 tokens and more.

## History

- 2026-12-24 · Opened. The kernel sources ran in an emulation of the lanes on the CPU. Against the scalar reference with the real shapes of heads and random weights, all checked rows at 2,040 to 2,060, 2,300 to 2,310 and 4,085 to 4,110 tokens chose the same positions, as rows of a chain, of a tree and of a prompt, and the largest error of an output was 4.3e-6 of its root mean square. Over 32,768 blocks with many equal keys, ten rows had the bits of the scalar scores and the same lists, and in nine of them equal scores stood across the last place. 63 more shapes of scores gave the scalar choice. Nothing was timed.

- 2026-12-24 · Reviewed by reading, before any run on a Mac. The short form got its read of whole pages back, with the read in fours as an arm.
- 2026-12-24 · Took in the attention of QWEN4-34 as it runs on the CI, whose GPU refuses groups of 1,024 threads for it. The long form and the choice now fall back to 512 and 256 threads. The emulation chooses exactly in each size. The timing fixes 1,024 for the attention.
- 2026-12-24 · The device code and [its tests](../../modules/apple-m5-pro/qwen4/compute/tests/choice.rs) ran on Linux, over an emulation of the device that compiles the kernels as C++. The four tests that need no full context pass. It accepts source that Metal refuses and says nothing about speed.
- 2026-12-24 · Took in the matrix units of QWEN4-34 for the short form. The long form stays in registers. In the matrix units two rows share one read of the history, and here each row has its own blocks, so whether they pay is open.
- 2026-12-24 · The long form got a second kernel in the matrix units, one row and one key head for each group. In the emulator it stays within 5e-3 of the registers. Registers stay the default until both are timed.
- 2026-12-24 · First run on Metal, on the CI's virtual GPU. The kernels compile, and the choice equals the scalar one at 2,064 to 33,001 tokens. Two tests of equal bits failed: the attention to every token got 512 threads there and the one to chosen blocks 1,024, and the size changes the order of the sums. Both now come from one fallback.
- 2026-12-25 · First runs on the M5 Pro. Its compiler refused the long form in the matrix units, because a product of 8 queries by 8 tokens has neither 16 rows nor 16 columns. The CI's GPU has no matrix units and could not show it. The kernel now scores 16 tokens by half of the dimensions at a time. With that, the tests of the attention and of the choice pass there.
- 2026-12-25 · Timed on the M5 Pro at 4,000 and 32,000 tokens. The [fastest forms](../../modules/apple-m5-pro/qwen4/attention.md#past-2051-tokens) are the same at both lengths, and `Form::new` takes them. Values stored in runs of four lost at 1 to 4 rows and did not pay at more, against the prediction, so that order is out of the code. Most of the time at 32,000 tokens is the choice, 3.35 ms of 4.55 at 8 rows with the store. The limit of 1.3 ms at 100,000 tokens is not timed yet, but at 32,000 the added time is already above it.
- 2026-12-25 · The short form lost 2% of the attention alone at 1 and 2 rows, because each read computed its address. It takes main's address lines again.
- 2026-12-25 · First times of the choice on the Mac mini. At 32,000 tokens the scores take 0.46 ms at 1 row and 3.08 at 8, more than all the rest of the attention. [QWEN4-64](qwen4-64.md) takes over their cost.
- 2026-12-24 · The engine takes the choice into its passes and moves memory between the experts and the texts. The size of the store at each length is tested on the CPU. The passes themselves have only been type-checked, and [the program for the whole engine](../../modules/apple-m5-pro/qwen4/compute/examples/long_context/time.rs) has not run.
- 2026-12-24 · The whole engine ran on the small made model in the emulated device. With a choice of 32 blocks and extents of 256 tokens, [its tests](../../modules/apple-m5-pro/qwen4/compute/tests/long.rs) pass: trees across both limits have the bits of plain steps, and a store that shrinks and grows changes no bit. Beside the reference, over 400 tokens, the engine leaves out 97.8% of the blocks that the reference leaves out, and the latest 32 blocks would leave out 56.0%. The first form of that comparison failed at 2,100 tokens, also before any choice. The cause was not the context: 25 of 320 rows were far off, each alone, and in all of them two experts had scores within 0.7% of the best one. The rounding to BF16 swaps such experts. The test now reads the experts that each token used and compares the rows that used the reference's: 358 of 400, all of them near.
- 2026-12-24 · After the merge of the store of issue 83, a tree no longer had the bits of plain steps, by about 1e-7. A missing expert now runs in the order of the file, and its products add up in another order, so the bits depended on what the store held. `Settings::registers` therefore converts it first. The default form still depends on that when it computes one or two rows. All tests of long texts passed again, also with garbage in the threadgroup memory before each threadgroup.
- 2026-12-24 · Open: with two engines in one process, the first pass of one gave wrong rows in some runs, about one in four, while the other was loading. Later passes were right, and one engine alone never failed, nor two that had loaded. The cause can be in the emulation or in the engine. The product loads one engine. In the emulation the tests run with `--test-threads=1`, and on the Mac they show whether it happens there.
- 2026-12-25 · **The times past 2,051 tokens are withdrawn.** The timing program stored the rows of its history but never kept them, so every index key in the extents was zero. Every score was then zero, and every row attended to the first 512 blocks, which lie together in memory. This voids the times of the selection and of the attention there, and with them the order of the forms and the verdict on values stored in fours: that order can only win when the chosen blocks lie apart. The times of the scores and those up to 2,051 tokens stand. The tests write their own keys and stand too. The forms and the order of the values are timed again over a history with its keys.

## Next step

Time the forms and the values in fours again at 4,000, 32,000 and 128,000 tokens, over a history with its index keys. Run the test of a full context, the stage check on sequences of 3,000 to 8,000 tokens and the timing of the whole engine at 100,000 tokens on the Mac mini.
