# Check the plan's room for the choice of blocks

Date: 2026-12-29

- **The plan's room is tested.** The memory plan gives what is left to the experts, so a part that takes more than its share would pass the ceiling unseen. [A test](../../modules/apple-m5-pro/qwen4/compute/tests/choice.rs) now compares the memory of a pass at the full context with `Parts::choice`.
- **Values stored in fours past the first 4,096 tokens stay out for now.** They need no second copy, but whole prompts of 32,000 and 99,000 tokens showed no gain. [QWEN4-75](../investigations/qwen4-75.md) has the times. They are older than the steady testbed and cannot tell a gain of 1% from none, so the question stays open.
