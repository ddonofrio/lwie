# Mix the streams of Qwen4 in two dispatches

[Issue #80](https://github.com/ddonofrio/lwie/issues/80) asked for the two mixes of a block and for the cost of a block's chain of dispatches. This change adds [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/stream_mix.metal), a check on rows of the real model and a program that times the dense part of the 40 blocks cut in several ways. [QWEN4-32](../investigations/qwen4-32.md) holds the hypothesis and the protocol.

## Decisions

- **The norm runs inside the first product.** Each stream has one scale, which the kernel applies to the sum of the stream's products. The trained norm multiplies a matrix weight once for all rows.
- **The source follows that of the dense products**, so both use the same code for the stored weights and the matrix units.
- **Two places for the scales.** Every group of the first kernel can compute them, or a few groups once, with the second kernel applying them. Both are built, and the timing decides.
- **A quad adds the four streams.** In registers each lane multiplies the gates of one stream, so the second half needs no threadgroup memory.
- **The choices start from the dense products' table.** A group shares at most 32 KiB, so a kernel that also sums squares gets a smaller group at 8 rows or more.
- **The mixed row can leave in BF16.** The check then gives each value a bound, since a gate can move by more than its sum's size suggests.
- **A third cut, as Splash makes it.** Splash adds a block's output in the norm of the next mix, so the arm with separate adds would flatter the fused chain.

## Validation

Tests on every machine cover the choices. Tests on Apple silicon compare both halves with the formulas in f64, and kernels without the norm have to fail. The sources ran as C++ with stand-ins for Metal in both units, over passes of 1 to 16 rows and with groups of 2 to 32 SIMD groups.

On the Mac mini the device tests and the stage check pass. [The journal](../investigations/qwen4-32.md) names the cause of each check that failed at first, against sums in f64.

## Result

Computing the scales once is faster from two rows on. Two dispatches for a mix do not beat Splash's three, which also add the output of the block before.

## Open work

The timing of the third form, `Norm::Given`, and the change of the last products if a form with that add wins.
