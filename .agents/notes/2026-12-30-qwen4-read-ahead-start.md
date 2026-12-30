# Read Qwen4 experts ahead at the start of a reply

## Problem

A block that misses an expert waits for the SSD. Reading guessed experts ahead takes 4 to 37 ms off the prompt and the first 256 tokens of a reply. With saved uses, the default, the next 768 tokens then take 7 to 14 ms longer, because the store lacks the memory of the guesses and few of them are needed ([issue #107](https://github.com/ddonofrio/lwie/issues/107), [QWEN4-49](../investigations/qwen4-49.md)).

## Change

- The reader is in the engine: [the rules](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/ahead.rs), [the rooms](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/ahead.rs) and [reads that let needed ones go first](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/files.rs). [Reading experts ahead](../../modules/apple-m5-pro/qwen4/read-ahead.md) explains it.
- A rule can end: `first=N` guesses only in passes that begin within N tokens after the prompt.
- The guesses take no memory of their own. They wait in one chunk of slots that the prompt had borrowed and that is free when it ends. The store has it back after those tokens, or before the next prompt.
- The account of the store can lend a range of slots, where it lent only the first ones.
- An arm of `speculate` names a rule after `@`. An arm without a rule has the same store.

## Risk

A thread that reads a guess writes into slots of the store. They come back only after every such read has ended or was dropped. A pass that finds one on its way goes on without the slots, and a prompt waits for it.

## Validation

On Linux the tests of the rules, the rooms, the reads and the account pass, and the macOS targets compile without a warning. No kernel has run. The device tests compare replies with and without guesses bit by bit: `guesses_in_borrowed_slots_change_no_bit` in `prompt.rs`, and those of `expert_step`, `expert_slots` and `verify`.

## Open

The device tests and the times. No rule is on by default. The one that wins goes on before this change merges.
