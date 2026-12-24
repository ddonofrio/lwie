# Add the replay of Qwen4 expert routes

[Issue #49](https://github.com/ddonofrio/lwie/issues/49) asks how concentrated expert routing is and what a store of a given size has to read. This change adds the part that needs no routes from the real model: [the measures](../../modules/apple-m5-pro/qwen4/compute/src/routing/mod.rs), [the replay](../../modules/apple-m5-pro/qwen4/compute/src/routing/store.rs) and [the report](../../modules/apple-m5-pro/qwen4/compute/examples/routing.rs). The [routing note](../../modules/apple-m5-pro/qwen4/routing.md) explains how to read it, and [QWEN4-15](../investigations/qwen4-15.md) holds the open question.

## Decisions

- Splash's policy is the control, so its replay has to be exact. The expected misses come from Splash's own `SlotRecycler.cpp`, called by [a small program](../../modules/apple-m5-pro/qwen4/compute/tests/fixtures/routing/generate.cpp), and not from a second reading of its code.
- The optimum ignores misses that are not counted, such as those of prompts. It is therefore a true lower limit for the counted ones.
- A policy that counts uses with a half-life joined the four of the issue. It costs one number for each expert and can start from earlier sessions.
- The report counts the blocks that wait besides the experts missed, because one wait covers all the misses of a block.

## Validation and open work

Without the module the tests do not compile: ``cannot find `routing` in `lwie_qwen4_metal` ``. The ten tests pass on Linux. Seven deliberate errors, one at a time, in the replacement rules, the optimum and the ranking of predictions each made a test fail.

On synthetic routes of the planned size, two sessions of 8,000 tokens, the whole report takes 17 seconds on four cores. Those routes say nothing about the model.

The [peer review](https://github.com/ddonofrio/lwie/pull/67) rebuilt the expected misses from Splash's code, byte for byte. It asked the routing note to state what the optimum bounds and that a wrong read-ahead evicts nothing in the replay.

The real routes, the comparison with Splash's counters and the rows of rejected proposals wait for the Mac mini.
