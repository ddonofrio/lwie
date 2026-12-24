# QWEN4-14 · Build a scalar reference of the Qwen4 trunk

**Status.** Confirmed · **Stage.** Implementation · **Scope.** Qwen4-35B-A3B, CPU, one text sequence · **Opened.** 2026-12-24

## Reason

[Issue #48](https://github.com/ddonofrio/lwie/issues/48) asks for a slow and correct forward pass that device code can be compared with. It also records what the tickets on routing, the prediction block and the head read.

## Explanation

The question is whether LWIE's own reading of the model agrees with Splash at 98% of the positions or more, by the rule of [issue #43](https://github.com/ddonofrio/lwie/issues/43). The prediction is that it does in both modes for keys and values, with the int8 mode closer to Splash. On the same day the maintainer made the mark relative: 98% of Splash's agreement with itself, which is 94.51% of the first choices or 95.07% of the odds. Confirmed means that the reference passes this mark, not the plain 98%.

A test whose expected values come from the same author as the code can repeat an error, as the type codes of [the module base](../notes/2026-12-24-qwen4-module-base.md#the-real-file-corrected-the-type-codes) showed. The expected values here come from llama.cpp, which runs a tiny model with the same weights.

## Evidence

- Code: [the reference](../../modules/apple-m5-pro/qwen4/compute/src/reference/mod.rs) and [the source of each formula](../../modules/apple-m5-pro/qwen4/compute/REFERENCE.md)
- Tests: [the comparison](../../modules/apple-m5-pro/qwen4/compute/tests/reference.rs) and [the generator that runs llama.cpp](../../modules/apple-m5-pro/qwen4/compute/tests/fixtures/reference/generate.cpp)
- [The run on the real file](../../benchmarks/results/qwen4-reference/README.md): agreement with both Splash captures, the captured blocks and the test of rounding

## History

- 2026-12-24 · Opened with the code and its synthetic tests. Computed from llama.cpp's inputs, each stage of the tiny model differs from llama.cpp by at most 1.7e-6 of the root mean square of its output. The logits of the whole pass differ by 1.1e-5. The chosen experts and the attended tokens are equal at every position.
- 2026-12-24 · Splash's recurrent norm uses an epsilon 128 times larger than llama.cpp and the original model. Its effect on real text is unknown.
- 2026-12-24 · The running Splash of the launch reports int8 keys and values with one f32 scale for each 256 values, which is the reference's int8 mode. Its size of 1,040 bytes for each token and attention block agrees.
- 2026-12-24 · Ran the real file on the Mac mini, over 4,096 positions. The f32 mode chooses Splash's first token at 95.80% and 96.02% of the positions, against the two captures, and the odds overlap by 96.14% and 96.23%. The int8 mode gives 95.63% and 96.04%, with 96.18% and 96.19%. This passes the maintainer's mark of 94.51% or 95.07%, which is 98% of Splash's agreement with itself. It misses a plain 98%.
- 2026-12-24 · The prediction that int8 would be closer to Splash failed over whole texts. It holds over the first 20 tokens only.
- 2026-12-24 · Changes of rounding size inside the reference, one of them Splash's larger epsilon, alter as many first choices as the distance to Splash. So rounding is enough to explain the rest, and no sign of a wrong formula was found. An error as small as the rounding stays possible.

## Next step

Compare device code with this reference block by block. Reopen the question if a device kernel and the reference differ by more than the changes of rounding size do, or if a capture with Splash's own rounding becomes possible.
