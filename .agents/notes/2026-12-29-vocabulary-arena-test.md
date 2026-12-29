# Check where the vocabulary dispatches read and write

[Issue 287](https://github.com/ddonofrio/lwie/issues/287) reviewed the tests. The Qwen3.5 test `arena_keeps_all_dispatch_inputs_disjoint` compared only sizes, so it stayed green with the partial scores on top of the bounds.

[Three tests](../../modules/apple-m5-pro/qwen3.5/compute/src/vocab_prune.rs) replace it. An encoder records the real arguments of `encode`, `encode_top` and `encode_top_refine`. The tests state each region of the arena and of the weights apart from the encoders, and check that every argument is in its place, aligned, inside its buffer, and that a dispatch writes no byte that another argument of it uses. A third test moves regions and needs each error. With the partial scores of `encode` moved onto the bounds, the old test passed and the new one failed with "VocabHigh: partial overlaps bounds". The identity of the two weight planes stays under its own name.

Two smaller points of the same issue came along. A test that only assigned two function pointers is gone, because the ignored device test calls both functions with the same types. Each [GGUF rejection](../../modules/apple-m5-pro/qwen3.5/compute/tests/gguf.rs) now names its reason, so a file refused for another cause no longer passes. The four tests stay apart, as their names already say which limit failed.

Only tests changed. They run on Linux too, without a device.
