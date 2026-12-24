# Multiply the dense matrices of Qwen4

[Issue #79](https://github.com/ddonofrio/lwie/issues/79) asked for the products of every dense matrix of a pass with 1 to 16 rows, at Splash's bandwidth or above. This change adds [one kernel source](../../modules/apple-m5-pro/qwen4/compute/src/dense_product.metal) for the five formats, [an order in memory](../../modules/apple-m5-pro/qwen4/compute/src/dense_product/arrange.rs) that keeps the bytes of the file, a check on rows of the real model and a timing program. [QWEN4-31](../investigations/qwen4-31.md) holds the hypothesis and the protocol.

## Decisions

- **One layout for all formats.** 32 outputs lie side by side, with codes, further bits and headers apart, so every load of a lane is aligned and the lanes of a SIMD group read consecutive bytes. The high bits of Q5_K and Q6_K are ordered so that one shift and one mask give those of four inputs.
- **A lane can share an output.** Matrices of 64 to 512 outputs give few threadgroups if each lane has an output of its own. The kernel therefore divides the inputs of an output among as many threads as the choice says.
- **A view carries the order of its matrix.** The result of a kernel over the wrong order is plausible numbers, so `Weights` marks its matrices, `prepare` changes the mark and a product refuses the wrong one. A plain buffer has no mark and stays unchecked.
- **Rows are f32 at the interface.** The matrix units round them to BF16 in registers. Rows stored in BF16 are arms of the measurement.
- **The adding form is a macro of the same kernel**, so it adds what the plain form stores.
- **The limit for rounded rows is a mean.** The stage check compared the largest error only. Issue #52 measured its 5e-3 as a root mean square, so the comparison now has that form too, with a bound on the largest error beside it.

Splash's kernels were read for their choices. The places of the operands in the matrix units come from its documentation and were confirmed on the device by issue #52.

## Validation

The arranged order is tested on every machine against the scalar decoders. The kernel source ran as C++ with stand-ins for Metal, its lanes as coroutines, over all formats, both units, passes of 1, 2, 3, 6, 11 and 16 rows and seven divisions of the work. All 1,536 cases pass; with matrices in the order of the file the comparison fails, as it must.

## Open work

The device check and every measurement on the Mac mini.
