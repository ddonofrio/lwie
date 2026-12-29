# List the Qwen3.5 pipelines once

[Issue 275](https://github.com/ddonofrio/lwie/issues/275), point 5. A pipeline of the main Metal library stood in an ordered table, in index arithmetic that depended on the features, in a second map from kernel to entry point and in the inventory of the tests. A new kernel had to keep the first three aligned.

[The catalogue](../../modules/apple-m5-pro/qwen3.5/compute/src/pipelines.rs) now has one row for each. A macro writes the table, the numbers and a direct `match` from the rows, at compile time. Rows that hold a place for no kernel in some builds say so. The two pipelines of the prepared vocabulary keep their places after the table, and the libraries that compile apart keep theirs.

`Spec` with 32 positions, which only the matrix units have, used to give the number of another pipeline. No caller asks for it. It now stops with a message, as the kernels of other libraries do.

## Checks

- [The golden list](../../modules/apple-m5-pro/qwen3.5/compute/tests/fixtures/pipelines.txt) was checked against the previous code first, and then against the new one.
- Both codes gave the same entry points, threads, source and number of every kernel in 31 feature sets, among them the default one, none, and batch and prefill alone and together.
- The optimized code for Apple silicon keeps one jump table in `pipeline_index`, called from the same place. No name is looked up while encoding.

The pipelines and the source that Metal compiles are the same, so nothing was timed. It was not run on an M5 Pro.
