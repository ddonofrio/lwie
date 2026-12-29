# Use the shorter recurrent step for 3 to 7 rows

## Problem

The recurrent step in less code ran in Qwen4 passes of exactly four rows, the only small size that had been timed besides one. [Issue #267](https://github.com/ddonofrio/lwie/issues/267) asked for the others.

## Change

Passes of 3 to 7 rows use it now. It takes 0.023 to 0.036 ms less at 3 rows, 0.2% of a pass, and 0.014 to 0.022 at 5 and 6. At 7 rows the difference is inside the noise and nothing is lost. 2 and 8 rows are level and keep the usual code. The bits are the same ([QWEN4-96](../investigations/qwen4-96.md)).

## Validation

A type check for macOS, on Linux. On a Mac, `the_short_code_keeps_every_bit` compares both versions and the default choice at every number of rows, as chains and as trees.
