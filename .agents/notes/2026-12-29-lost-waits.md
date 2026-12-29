# Find a lost wait between SIMD groups in CI

[Issue 257](https://github.com/ddonofrio/lwie/issues/257). A `threadgroup_barrier` was missing from `lwie_sift_settle` ([QWEN4-95](../investigations/qwen4-95.md)), every device test passed without it, and only an emulator outside the repository showed it. A pull request that removes the barrier now fails.

[The new test](../../modules/apple-m5-pro/qwen4/compute/tests/choice_apart.rs) compiles the kernels that choose the 512 blocks as C++ on Linux. [A small part of Metal](../../modules/apple-m5-pro/qwen4/compute/tests/apart/metal.h) runs each lane as a coroutine and each SIMD group alone up to the next wait of its threadgroup, in order and then backward. Threadgroup memory starts with bits that are no number. [The program](../../modules/apple-m5-pro/qwen4/compute/tests/apart/choice.cpp) compares the exact, near and sifted choices with a scalar one, for prompts and passes of 16 rows after 2,070, 2,600, 9,001 and 24,002 tokens.

A second test removes the barrier of QWEN4-95 from the source and expects other blocks. They appear at 2,600 and 9,001 tokens in both orders. Both tests take 27 s on four processors.

## What else it sees

Each `threadgroup_barrier` of the covered kernels was removed alone, once. The program noticed all but eight: by other blocks, by a crash or by a loop without its end. The eight:

- After `last` in the search loop of `lwie_choice_select`, `lwie_choice_settle` and `lwie_sift_settle`.
- In `lwie_choice_settle`, after the clearing of `lows`, after `before[end][0] = found[0]` and after `out_below` and `in_above`.
- In `lwie_sift_settle`, after `in_above` and after `width`.

Whether these eight are needed was not studied, so they stay. The test does not cover waits between the lanes of one SIMD group, the attention kernels, or `lwie_choice_score_own`.

No kernel changed, only a comment beside the barrier, so nothing was timed.
