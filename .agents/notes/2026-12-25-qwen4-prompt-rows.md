# Hide a part of the wait for the n-gram rows of a new Qwen4 prompt

A text that was not read before has its n-gram rows on the SSD, and block 1 needs them ([issue #201](https://github.com/ddonofrio/lwie/issues/201), [QWEN4-88](../investigations/qwen4-88.md)).

## Decisions

- **Prompts of 512 tokens or more read their rows first**, with 96 threads, and ask for the experts of the later blocks afterwards. Decode steps keep 48 threads.
- **From two chunks on, the first half of the first group runs blocks 1 to 3 alone** while the rows of the other half arrive. One chunk in two halves is slower, so it stays whole.
- **It changes no bit.** The first token comes 47 ms sooner at 4,000 tokens, 96 at 8,000 and 80 at 32,000. With cached rows nothing is lost beyond the spread of the visits.
- **`plain_step prompt --cold-rows` drops the cached rows.** Published times of the engine alone without it leave this wait out.

## Validation

The times are from the Mac mini at 5b200225, where the three options were still off. At ef2ac2d8, with them on, the device tests pass and the default is level with cached rows up to 8,000 tokens.

## Open work

Rows take about four times as long inside a pass as alone. The cause is not known.
