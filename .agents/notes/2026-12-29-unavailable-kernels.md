# Tell a missing system header from a missing file

[Issue 287](https://github.com/ddonofrio/lwie/issues/287). The [compile check of the Qwen4 draft](../../modules/apple-m5-pro/qwen4/compute/tests/draft_run.rs) skipped all its forms when a diagnostic said "file not found", so a lost header of this repository looked like an old macOS. Now only the two headers of the matrix units count, and only for the first form: once one compiled, the headers are there. The skip says "unavailable". A test holds the classification with both system headers, a project header and another error. It runs on a Mac.

The [decoder test](../../modules/apple-m5-pro/qwen4/compute/tests/decode.rs) of ranges repeated its cases where a block is one value. F32, F16 and BF16 each had 42 calls for 12 distinct pairs of start and length. The lists are now sets, so the distinct cases stay the same, and the quantized formats keep their 42.

One explicit outcome for each native test that finds no matrix units stays open. It touches 21 files, some of them in the engine, and the issue leaves it to a future runner.
