# Read Qwen4 experts ahead at the start of a reply

## Problem

A block that misses an expert waits for the SSD. Reading guessed experts ahead takes 4 to 37 ms off the prompt and the first 256 tokens of a reply. With saved uses, the default, the next 768 tokens then take 7 to 14 ms longer, because the store lacks the memory of the guesses and few of them are needed ([issue #107](https://github.com/ddonofrio/lwie/issues/107), [QWEN4-49](../investigations/qwen4-49.md)).

## Change

- The reader is in the engine: [the rules](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/ahead.rs), [the rooms](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/ahead.rs) and [reads that let needed ones go first](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/files.rs). [Reading experts ahead](../../modules/apple-m5-pro/qwen4/read-ahead.md) explains it.
- A rule can end: `first=N` guesses only in passes that begin within N tokens after the prompt.
- The guesses take no memory of their own. They wait in one chunk of slots that the prompt had borrowed and that is free when it ends. The store has it back after those tokens, or before the next prompt.
- The account of the store can lend a range of slots, where it lent only the first ones.
- An arm of `speculate` names a rule after `@`. An arm without a rule has the same store.
- Two guesses for each block in the first 256 tokens are on by default, while passes miss four experts or more: `ReadAhead::START`. `Settings::ahead` changes the rule or turns it off.
- An engine whose kernels do not wait for the host gives no slots to guesses.

## Risk

A thread that reads a guess writes into slots of the store. They come back only after every such read has ended or was dropped. A pass that finds one on its way goes on without the slots, and a prompt waits for it.

## Validation

At `85bd001a`, before the default: 42 device tests pass, and 80 accepted processes have equal replies. With saved uses three replies of 1,024 tokens take 48.4 ms less in the median, 55.2 from an empty store ([figures](https://github.com/ddonofrio/lwie/issues/107#issuecomment-8209705996), [review](https://github.com/ddonofrio/lwie/issues/107#issuecomment-8210415883)). The change that makes the rule the default has passed the Linux tests, and its macOS code compiles without a warning. It has not run on a device.

## Open

The device tests with the default, a repeated control, replies of 4,096 tokens, and prompts and contexts of 10,000 tokens or more.
