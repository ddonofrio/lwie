# Start a new Qwen4 prompt before all of its n-gram rows are there

This change brings the code of pull requests [203](https://github.com/ddonofrio/lwie/pull/203) and [207](https://github.com/ddonofrio/lwie/pull/207) to main, for [issue #201](https://github.com/ddonofrio/lwie/issues/201). [The earlier note](2026-12-25-qwen4-prompt-rows.md) has the decisions, and [QWEN4-88](../investigations/qwen4-88.md) the measurements.

## Decisions

- **The first token of a new text comes 9.1% sooner at 1,000 tokens and 6.0% at 4,000**, timed again with the fan at its maximum. A text read before loses nothing.
- **The first half of a prompt runs six blocks ahead.** Three are 15.6 ms slower at 4,000 tokens.
- **A smaller first part is out.** Its absent experts are read twice, which costs more than the wait it hides.
- **A prompt pass that finds out by its first blocks how to read its experts still does** (`Options::probe`). It has fewer than 512 tokens, so none of the new forms but the earlier rows and the later memory touch it.
- **The store counts what the draft borrows.** While its memory is on the way, `make_room` compares the plan less the lent slots with the size it will have.

## Validation

All 86 device tests of these parts pass on the Mac mini at d0d1733e, before the smaller first part was taken out. After that the tests of the first group and of the later memory pass in the emulator.

## Open work

A lead of 8 or 10 blocks may hide more: the device is still idle for 40 ms at 4,000 tokens.
