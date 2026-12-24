# Measure the layouts and kernels of Qwen4's expert pass

[Issue #52](https://github.com/ddonofrio/lwie/issues/52) asks for the fastest layout of a routed expert. This change adds [five layouts](../../modules/apple-m5-pro/qwen4/compute/src/expert.rs), [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/expert_pass.metal), [the program that checks and times them](../../modules/apple-m5-pro/qwen4/compute/tests/expert_pass_metal.swift) and [the protocol with its results](../../modules/apple-m5-pro/qwen4/expert-pass.md). The investigations are [QWEN4-18](../investigations/qwen4-18.md) to [QWEN4-24](../investigations/qwen4-24.md).

## Decisions

- **Splash is read, not copied.** Its kernels show which choices it made. LWIE's kernels apply a scale to a sum of 32 products at one and two rows and read the 4-bit codes of down in the matrix units. The kernels began with gate and up in one SIMD group. Splitting them, as Splash does, was faster. The idea of chaining both products in one dispatch is Splash's too, and here it lost.
- **Equal sizes.** All layouts hold the same bytes, so speed alone decides, together with the conversion on a miss. The `tiles` layout wins, and `nibbles` is close to it and converts inside the slot.
- **The layouts share the kernels.** Only the address of a run of 64 inputs changes, so a difference in time belongs to the layout.
- **4-bit weights in the matrix units.** The device multiplies plain 4-bit integers straight from memory, which Splash does not use for its experts. The `nibbles` layout orders the down codes for it.
- **The read alone is measured.** It gives the bound of this Mac in place of the stated bandwidth.

## Validation

`cargo test` covers the layouts against the addresses that the kernels use. The first version of the size table counted Q8_0 blocks as 256 values, and the fixture's own decoder refused it.

No Metal compiler exists on the cloud machine. The kernel source was compiled as C++ with small stand-ins for Metal's types, and its 32 lanes ran as coroutines. Twelve combinations of layout and method matched the scalar decoders for tiles of 1, 2, 3, 6 and 8 rows. The Swift program was type-checked against stand-ins for Metal. On the M5 Pro the matrix kernels first failed to compile, because `decltype` of an operand keeps its address space there. With that type corrected, all 28 kernels matched the scalar decoders over real experts. The same emulation later passed two forms that the device refused or computed wrongly, a product of fewer than 8 rows and one of 8 by 16, so it does not replace the device check.

## Limits

These are isolated kernels. Splash's pass is faster from two rows when it chains both products. [The report](../../modules/apple-m5-pro/qwen4/expert-pass.md#against-splash) compares both in one program.

## After the review

- The opening that Splash's profile found is mostly not in its kernel. The profile measured it with every expert resident, so the SSD reads and most of the repack come on top. [The report](../../modules/apple-m5-pro/qwen4/expert-pass.md#where-the-opening-is) separates them.
- An estimate of 2.4 ms for a step of one row counted one gain twice. 2.46 ms is the best time measured with the shared expert.
- CI's newer Clippy refuses `chunks_exact` with a constant size. Run the current stable Clippy before a push.

## The runs that followed

- [QWEN4-25](../investigations/qwen4-25.md) to [QWEN4-27](../investigations/qwen4-27.md) measured the pass with missing experts, against Splash's own kernels and with extra dependent dispatches.
- The wrong sums of a product of 8 rows by 16 columns were most likely ours: `matmul2d_descriptor` takes rows, outputs and then inputs, and the call swapped the last two. The emulation repeated the same mistake, so it did not show it. The corrected product passes on the device.
- Results: chaining makes Splash's pass 0.3 ms faster at 4 rows and 0.6 at 8, and ours leads at one row. A missing expert is best run in the file's order and converted beside down. An almost empty dependent dispatch costs about 1 µs, so the number of dispatches does not explain the time around Splash's passes. Encoding the shared expert first always helped ours.
- One dispatch without the copy that made our first form slow now wins over two, in [QWEN4-24](../investigations/qwen4-24.md). Splash's code gave the decisive change: decode the scales of down once for each column. Ours trails Splash's chained pass by 2% to 5% from three rows and leads by 6% at one.
- Converting a missing expert in a command after the step pays only where the GPU is idle.
- Splash stores gate, up, the hidden rows and the output in BF16, and our kernels the hidden rows only. Against our reference its pass differed by 5.8e-3, over the limit of 5e-3. The limit stays, and Splash's output is now compared with a reference that rounds what it rounds.
