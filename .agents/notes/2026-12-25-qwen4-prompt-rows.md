# Hide a part of the wait for the n-gram rows of a new Qwen4 prompt

A text that was not read before has its n-gram rows on the SSD, and block 1 needs them ([issue #201](https://github.com/ddonofrio/lwie/issues/201), [QWEN4-88](../investigations/qwen4-88.md)).

## Decisions

- **Prompts of 512 tokens or more read their rows first**, with 96 threads, and ask for the experts of the later blocks afterwards. Decode steps keep 48 threads.
- **The rows start before the pass takes its working memory.** That wins 8 to 23 ms at every length.
- **From two chunks on, the first half of the first group runs blocks 1 to 6 alone** while the rows of the other half arrive. One chunk in two halves is slower, so it stays whole.
- **The expert store gets its memory back while the first step runs**, and not before the first token. That wins 8 to 14 ms at every length, with cached rows too.
- **It changes no bit.** With dropped rows the first token comes about 70 ms sooner at 4,000 tokens on one text and 114 on another. With cached rows nothing is lost beyond the spread of the visits.
- **`plain_step prompt --cold-rows` drops the cached rows.** Published times of the engine alone without it leave this wait out.

## Validation

The times are from the Mac mini at 5b200225, where the three options were still off. At ef2ac2d8, with them on, the device tests pass and the default is level with cached rows up to 8,000 tokens.

## Open work

The SSD gives about 220,000 small reads a second, inside a pass and alone, so a new prompt of 4,000 tokens needs about 150 ms of them. A smaller first section could hide more.
