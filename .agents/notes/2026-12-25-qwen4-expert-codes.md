# Leave expert rows of 8 bits out of the Qwen4 prompt

[Issue #170](https://github.com/ddonofrio/lwie/issues/170) wants the routed experts of a prompt at the rate of the matrix units. With BF16 rows the best form already ran at four fifths of the rate that the same kernels reach without decodes. The M5 multiplies 8 bits twice as fast, so kernels over rows of 8 bits were written and timed.

They take 5.76 to 8.04 ms a block and chunk against 4.82, so they did not enter `main`. [QWEN4-80](../investigations/qwen4-80.md) has the figures, the likely cause and the one variant that was not tried.

`prompt_experts` keeps `peak8-16` and `peak8-32`, which time the matrix units alone over 8 bits.
