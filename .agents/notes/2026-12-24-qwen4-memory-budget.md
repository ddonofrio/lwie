# Rank the uses of 1 GB above Splash on Qwen4

[Issue #53](https://github.com/ddonofrio/lwie/issues/53) asks where the memory that LWIE may hold above Splash gains the most. [The note](../../modules/apple-m5-pro/qwen4/memory-budget.md) has the ranking and every figure, and [QWEN4-28](../investigations/qwen4-28.md) the decision: experts by default, the best measured use in Splash. At LWIE's larger store the model's own block may still compete.

## Decisions

- The comparison runs in Splash, because LWIE had no loop for this model then. With temperature 0 and a fixed number of rows every arm makes the same text, so runs compare cycle by cycle.
- Splash has no option for its read-ahead. [A script](../../scripts/splash_store.py) adds a threshold and a depth to a separate copy, controlled by environment variables, so that one binary runs every arm.
- A second round was added after the first, because short texts never fill a larger store and because read-ahead turned out to help.

## Validation and open work

82 runs finished on the Mac mini and none failed. The reader's tests use synthetic runs. The patch passes a syntax check of Splash's source on Linux and was built on the Mac.

The times are provisional, because they were taken before [the rule for steady timing](../../benchmarks/steady.md). LWIE's own loop has to repeat the comparison. Read-ahead beside a store larger than Splash's is not measured.
