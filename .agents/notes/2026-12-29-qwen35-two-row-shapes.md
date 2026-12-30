# Give passes of two rows the kernel shapes that win

## Problem

In Qwen3.5 passes of two rows, the products of down and of both mixers read their weights slower than the fastest layout. [Issue #295](https://github.com/ddonofrio/lwie/issues/295) asked whether the kernel shape is the cause.

## Change

- Down and the row blocks of attention have a new shape in the table of `spec_q8.rs`: four rows for each SIMD group.
- The recurrent mixers win with one row for each SIMD group, in the same layout as attention. So they have a kernel of their own, `Kernel::SpecRecurrentTwo`, and a pass says which mixer it encodes.
- The prediction head and joint passes of two rows take the shapes of the table too. Their bits stay the same. Their time was not measured.

A whole pass of two rows takes 0.7% to 0.8% less in four processes, with the same bits ([SPLASH-07](../investigations/splash-07.md)). Other widths keep their kernels.

## Validation

The pipelines of the eight feature sets and a type check for macOS, on Linux. On a Mac, `every_column_of_every_projection_matches_the_single_position_kernel_bit_for_bit` covers the new kernel, because it encodes the recurrent tensors as a pass does.
