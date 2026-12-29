# Take the forms that lost out of the code

## Problem

`main` held forms that stayed switched off after their measurement. Each one costs reading, tests and compile time and serves nobody.

## Change

A form that loses or gains nothing leaves the code, after an independent review of its evidence. Its journal entry keeps the figures and links to the last commit that has the code, `95430c05`. Each removal is a commit of its own.

- `ChunkedReader::Joint` of Qwen3.5, which read the K/V caches once for all rows of a pass. It loses at every length and width, up to 15% ([ATTN-03](../investigations/attn-03.md), [issue #63](https://github.com/ddonofrio/lwie/issues/63)).
- `state_pairs` of Qwen4 prompts. It was at 2,549.8 ms for 4,000 tokens where `state_sums` took 2,509.0, and `state_joined` replaced both ([QWEN4-76](../investigations/qwen4-76.md), [issue #191](https://github.com/ddonofrio/lwie/issues/191)).
- `state_blocks` of Qwen4 prompts, the default state in four kernels. It takes 142 ms for 4,096 tokens and `state_joined` 99. `state_rounded` keeps its kernels until issue #191 is decided. After the preprocessor, the kernels of both forms that stay are the same text as before.
- The study of the model's own block as a second opinion: the program, its script, its forms on the reference and their tests. The block adds 0.39 ms to a cycle when sampling and 0.44 at temperature 0, against limits of 0.20 and 0.23 ([QWEN4-92](../investigations/qwen4-92.md), [issue #144](https://github.com/ddonofrio/lwie/issues/144)).
- `Chaining::Always` of the expert step, a chained dispatch for the experts that a block misses. It takes 15.2 ms against 14.5 at 4 rows with 6,614 slots ([QWEN4-36](../investigations/qwen4-36.md), [issue #84](https://github.com/ddonofrio/lwie/issues/84)).
- `Conversion::Later` of the expert step, products with a missing expert in the order of the file. Its time stayed within two visits of one arm, and the bits of a row then depend on what the store holds, so it can never be on (QWEN4-36, issue #84).
- The guesses of the next block's experts in the expert step, behind a macro that no path turned on. They are a count without a use: 13 to 22 wrong reads for each right one in long contexts. `prompt::Guess`, which reads ahead inside a prompt, stays (QWEN4-36, [issue #107](https://github.com/ddonofrio/lwie/issues/107)).
- `four_lists` of Qwen4 prompts, one joined list of blocks for four rows. Its stage takes 828 ms at 32,000 tokens where two rows a list take 771 ([QWEN4-84](../investigations/qwen4-84.md), issue #191).
- `Options::prime` of Qwen4 prompts, which left the experts of the last tokens in the store, with the program that timed it. The first token came 2 to 9 ms later and no step was shorter ([QWEN4-99](../investigations/qwen4-99.md), [issue #91](https://github.com/ddonofrio/lwie/issues/91)). `plain_step prompt --after` now fills the store by plain steps.
- `ExpertForm::joined` of Qwen4 prompts, both products of an expert in one dispatch. It keeps the device busy 10.0 to 16.8 ms longer at 32 to 256 tokens, and no first token comes earlier ([QWEN4-103](../investigations/qwen4-103.md), [issue #194](https://github.com/ddonofrio/lwie/issues/194)).

Some of these removals wait for a measurement, because the review found a case that nobody timed. A form that wins its measurement comes back by a revert of its commit:

- `Chaining::Always`: whole passes of 5 to 8 rows that miss experts ([correction](https://github.com/ddonofrio/lwie/issues/84#issuecomment-8192455956)). Its commit is under the ones of `Conversion::Later` and of the guesses, so revert those two first.
- The second opinion: more replies at temperature 0 in the replay ([correction](https://github.com/ddonofrio/lwie/issues/144#issuecomment-8192456363)).
- The guesses of the expert step: a reply after one of another kind.
- `four_lists`: prompts of 2,500 to 8,000 tokens.
- `Options::prime`: a cold store.

## Validation

The checks of the repository on Linux, and a type check of both compute libraries for macOS. The kernels compile only on a Mac, so `./scripts/check` there at the final commit decides.
