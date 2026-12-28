# Keep the price of a Qwen4 row equal at every length

Issue [#189](https://github.com/ddonofrio/lwie/issues/189). A further row of a pass costs more in a long text, and the speculation loop has one table of prices for every length. A loop with the measured prices ran beside it on the Mac mini, and no gain showed: 0.991 of its speed at 97,000 tokens (95% interval 0.955 to 1.028). [The results](../../benchmarks/results/qwen4-speculation/README.md#a-price-by-the-length-of-the-text) have every length.

## Decision

- **The loop keeps its table.** The rule fixed before the run asked for an interval above 1 at 97,000 tokens. The model of issue #121 had expected 2.7% more speed there, with its texts of short prompts.
- **`long_context --rows` stays.** It times passes of any number of rows by the length of the text, first with the experts that they miss and again with all in memory.

## What was tried

[Commit eb16ae10](https://github.com/ddonofrio/lwie/commit/eb16ae101) holds the change with its tests. It adds to each row after the first what the length of the text costs. It also lets the learned factor rise to 3: its limit compares a cycle with the table's time for the whole cycle, first row included, which holds the factor near 1. The run tested both together.

## Open work

The standard error was 1.9% at 97,000 tokens, so a small gain or loss stays possible. A test of the 1% range needs about four times the replies or more, or texts that repeat themselves less than `code-rust`.

A second try takes the prices alone as one of its forms, because this run changed the prices and the limit of the factor together, and one may hide the other. A price that follows the missing experts comes first (issues [#138](https://github.com/ddonofrio/lwie/issues/138) and [#190](https://github.com/ddonofrio/lwie/issues/190)): at 97,000 tokens they take 5.0 ms of a pass of 8 rows, against 0.36 ms a row for the length.
