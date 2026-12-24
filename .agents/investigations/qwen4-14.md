# QWEN4-14 · Build a scalar reference of the Qwen4 trunk

**Status.** Open · **Stage.** Implementation · **Scope.** Qwen4-35B-A3B, CPU, one text sequence · **Opened.** 2026-12-24

## Reason

[Issue #48](https://github.com/ddonofrio/lwie/issues/48) asks for a slow and correct forward pass that device code can be compared with. It also records what the tickets on routing, the prediction block and the head read.

## Explanation

The question is whether LWIE's own reading of the model agrees with Splash at 98% of the positions or more, by the rule of [issue #43](https://github.com/ddonofrio/lwie/issues/43). The prediction is that it does in both modes for keys and values, with the int8 mode closer to Splash.

A test whose expected values come from the same author as the code can repeat an error, as the type codes of [the module base](../notes/2026-12-24-qwen4-module-base.md#the-real-file-corrected-the-type-codes) showed. The expected values here come from llama.cpp, which runs a tiny model with the same weights.

## Evidence

- Code: [the reference](../../modules/apple-m5-pro/qwen4/compute/src/reference/mod.rs) and [the source of each formula](../../modules/apple-m5-pro/qwen4/compute/REFERENCE.md)
- Tests: [the comparison](../../modules/apple-m5-pro/qwen4/compute/tests/reference.rs) and [the generator that runs llama.cpp](../../modules/apple-m5-pro/qwen4/compute/tests/fixtures/reference/generate.cpp)
- **Missing.** The run on the real file, the agreement with Splash in both modes and the error of the captured blocks. They need the Mac mini and the result of issue #43.

## History

- 2026-12-24 · Opened with the code and its synthetic tests. Computed from llama.cpp's inputs, each stage of the tiny model differs from llama.cpp by at most 1.7e-6 of the root mean square of its output. The logits of the whole pass differ by 1.1e-5. The chosen experts and the attended tokens are equal at every position.
- 2026-12-24 · Splash's recurrent norm uses an epsilon 128 times larger than llama.cpp and the original model. Its effect on real text is unknown.
- 2026-12-24 · The running Splash of the launch reports int8 keys and values with one f32 scale for each 256 values, which is the reference's int8 mode. Its size of 1,040 bytes for each token and attention block agrees.

## Next step

Run the real file on the Mac mini in both modes and compare the logits and the five captured blocks with Splash's record from issue #43. If the agreement is below 98%, find the first position and block that diverge, and test the epsilon of the recurrent norm first.
