# Build the recurrent step of Qwen4

[Issue #81](https://github.com/ddonofrio/lwie/issues/81) asked for the step that checks the rows of a tree and reads and writes the recurrent state once a cycle. [The note of the step](../../modules/apple-m5-pro/qwen4/recurrent-step.md) explains it.

The host plans each pass and the kernel follows the plan. The plan is tested with lists of tokens in place of states, and a scalar emulation runs it on the tiny model of the reference. The reference now also gives the products and the gated rows of a recurrent block, so a check can compare the step without its output matrix.

The first kernel walked the tree in registers. The Mac mini showed that it is faster to leave the state alone and to take each query back over the rows before it. That form won from 2 rows on, tied at one, and replaced the walk. Kept rows can also wait for several passes before the state is written, which Splash does not do.

## Validation and open work

On the Mac mini the state after passes of trees equals the state of plain steps in every bit, in all 30 blocks of the real model. The outputs equal plain steps within rounding. That departs from the ticket, which asked for equal bits there too.

Single values missed the ticket's limit of 1e-5 against the f32 reference in ten blocks, by up to 5.0e-5. The design raised the limit, because the reference itself misses it against f64. The errors still had a cause worth finding: the kernel rounded the small part of the decay's exponent away, and the state drifted a little further with each token. A test on the device now covers a slow decay over 200 tokens. With the fix the largest error on the real model is 1.3e-5 against the f32 reference and 1.0e-5 against f64, where the reference itself has 1.4e-5. Three blocks still pass 1e-5 against the f32 reference, so the check passes only under the limit that the design set.

Three lessons. An error that is within a reasonable limit can still grow with the length of the text. A synthetic test with exponents unlike the model's hides exactly this. And Splash's own times, each dispatch alone, are no paired control.

[QWEN4-33](../investigations/qwen4-33.md) and [QWEN4-48](../investigations/qwen4-48.md) hold every arm. The code of the forms that lost is in commit `f0b0646`.
