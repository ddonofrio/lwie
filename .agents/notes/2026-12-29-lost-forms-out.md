# Take the forms that lost out of the code

## Problem

`main` held forms that stayed switched off after their measurement. Each one costs reading, tests and compile time and serves nobody.

## Change

A form that loses or gains nothing leaves the code, after an independent review of its evidence. Its journal entry keeps the figures and links to the last commit that has the code, `95430c05`. Each removal is a commit of its own.

- `ChunkedReader::Joint` of Qwen3.5, which read the K/V caches once for all rows of a pass. It loses at every length and width, up to 15% ([ATTN-03](../investigations/attn-03.md), [issue #63](https://github.com/ddonofrio/lwie/issues/63)).
- `state_blocks` of Qwen4 prompts, the default state in four kernels. It takes 142 ms for 4,096 tokens and `state_joined` 99. `state_rounded` keeps its kernels until issue #191 is decided. After the preprocessor, the kernels of both forms that stay are the same text as before.
- `ExpertForm::joined` of Qwen4 prompts, both products of an expert in one dispatch. It keeps the device busy 10.0 to 16.8 ms longer at 32 to 256 tokens, and no first token comes earlier ([QWEN4-103](../investigations/qwen4-103.md), [issue #194](https://github.com/ddonofrio/lwie/issues/194)).

Four more were prepared and stay as on `main`, because a measurement can still find a case where they win. Their removals come in a second change, and the history of the branch keeps them ready:

- `state_pairs` of Qwen4 prompts (`898a854e`): nobody timed it on short prompts ([issue #319](https://github.com/ddonofrio/lwie/issues/319)).
- `Chaining::Always` of the expert step (`f6afa5c9`): whole passes of 5 to 8 rows that miss experts ([issue #321](https://github.com/ddonofrio/lwie/issues/321)).
- `Conversion::Later` of the expert step (`0866b67a`): it can never be on, because the bits of a row then depend on what the store holds. It shares its kernels with `Chaining::Always`, so both leave or stay together ([issue #84](https://github.com/ddonofrio/lwie/issues/84)).
- The study of the model's own block as a second opinion (`7aeae3ac`): more replies at temperature 0 ([issue #322](https://github.com/ddonofrio/lwie/issues/322)).

## Validation

The checks of the repository on Linux, and a type check of both compute libraries for macOS. The kernels compile only on a Mac, so `./scripts/check` there at the final commit decides.
