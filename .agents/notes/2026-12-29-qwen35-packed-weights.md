# Read the weights of four heads in one load from 10,000 positions

## Problem

The exact attention reader of Qwen3.5 loaded the four weights of a position one by one ([issue #307](https://github.com/ddonofrio/lwie/issues/307)).

## Change

From 10,000 positions the automatic choice of the chunked reader is a kernel that stores the weights as `[position][head]` and loads four at once. The sums and their order are the same. Wide passes take 0.05% to 0.08% less time at 50,000 and 100,000 tokens, and plain steps are level ([ATTN-05](../investigations/attn-05.md)). `chunked_reader=split` keeps the earlier kernel at every length.

## Risk

The outputs keep every bit, checked at 1 to 8 rows and four lengths. Below 10,000 positions the kernel is not shown to be level, so the earlier one stays there.

## Validation

Unit tests of the choice and a type check for macOS, on Linux. The kernel, its bits and its times ran on the M5 Pro at `2564df8a`.

## Open

The device tests on the M5 Pro at the final commit.
