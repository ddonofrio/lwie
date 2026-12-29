# Take the forms that lost out of the code

## Problem

`main` held forms that stayed switched off after their measurement. Each one costs reading, tests and compile time and serves nobody.

## Change

A form that loses or gains nothing leaves the code, after an independent review of its evidence. Its journal entry keeps the figures and links to the last commit that has the code, `95430c05`. Each removal is a commit of its own.

- `ChunkedReader::Joint` of Qwen3.5, which read the K/V caches once for all rows of a pass. It loses at every length and width, up to 15% ([ATTN-03](../investigations/attn-03.md), [issue #63](https://github.com/ddonofrio/lwie/issues/63)).

## Validation

The checks of the repository on Linux, and a type check of both compute libraries for macOS. The kernels compile only on a Mac, so `./scripts/check` there at the final commit decides.
