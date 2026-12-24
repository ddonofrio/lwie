# State the block counts and memory conditions of the second benchmark study

The engine now chooses the number of shared prompt blocks from the prefix copies it holds. The [study](../../benchmarks/results/omnicoder-m5-pro-v3/method.md#arms) runs without copies, so its arms take four and eight blocks where a default load with the head takes three and six at some lengths. The method states the counts and the estimated difference.

The peak memory of llama.cpp depends on whether the same program ran before. The v0.0.1 ledgers hold the order of every process and show that the published medians come from the state with the lower peak. The [method](../../benchmarks/results/omnicoder-m5-pro-v3/method.md#reading-the-values) and the report text say so.

Validation: the installer applies to the engine at `b3a28d4` and the result passes `cargo check` for `aarch64-apple-darwin`, without linking or running on Metal. The study tests pass on Linux.
