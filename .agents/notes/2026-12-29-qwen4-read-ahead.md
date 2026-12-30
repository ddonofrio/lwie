# Read Qwen4 experts ahead by a rule, off

## Problem

The route of the expert step could write which experts the next block needs, and nothing read that. The reader was in a branch of 25 December that never joined `main`. Timed there on 29 December, it made the first reply of a process 86 to 95 ms shorter with the same text ([issue #107](https://github.com/ddonofrio/lwie/issues/107)).

## Change

- The reader is in today's engine: [the rules](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/ahead.rs), [the rooms](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/ahead.rs) and [reads that let needed ones go first](../../modules/apple-m5-pro/qwen4/compute/src/expert_store/files.rs). [Reading experts ahead](../../modules/apple-m5-pro/qwen4/read-ahead.md) explains it.
- **It is off.** `Settings::ahead` is zero, the routes compile without guesses, and the threads read as before.
- The rooms count in the memory plan at every length of a text, because the store now changes its size with the text.
- An arm of `speculate` names a rule after `@`. The other marks of an arm stay as they were.

## Validation

On Linux the tests of the rules, the rooms, the reads and the plan pass, and the macOS targets compile without a warning. The device tests of `expert_step` and `verify` compare replies with and without guesses bit by bit and have to pass on the Mac.

## Open

Its time on today's engine, which reads a prompt without guesses and misses fewer experts. [QWEN4-49](../investigations/qwen4-49.md) has the plan.
