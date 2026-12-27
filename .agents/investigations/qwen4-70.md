# QWEN4-70 · Does a pass gain from a recurrent step in less code?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 16 rows · **Opened.** 2026-12-25

## Reason

[Issue #160](https://github.com/ddonofrio/lwie/issues/160). A pass sorted by kernel takes 0.9 ms less at one row and 1.1 at 4 and 8, so a change of kernel costs time. The recurrent step runs 30 times in a pass, each time behind another kernel.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A dense product behind another kernel takes longer the more code the kernels have, and short kernels won in whole passes ([QWEN4-51](qwen4-51.md)). The recurrent kernel writes several of its steps out: three inputs with four taps each, and one way back for each query of a SIMD group |
| Mechanism | A core loads the code of a kernel again after other kernels ran, probably from a cache of instructions. Less code loads sooner. Competing explanation: loops cost more at run time than the load saves |
| Prediction | At most 0.09 ms less at one row and 0.10 at 4 |
| Limit of the gain | The estimate of issue #160 by number of dispatches, which is that prediction |
| Control | The usual kernels, twice in the same program |
| Inputs | Trees over a code text and a prose text, each expert in memory |
| Invariants | Outputs and state keep every bit, in f32 and BF16 |
| Falsifier | The short kernel saves less than the two equal arms differ, or its sign changes between the texts |
| Measurement | `verify_pass short`: every arm runs each pass, in a rotating and mirrored order, at 1, 2, 4, 8 and 16 rows |
| Arms | Short code with 8 SIMD groups and with 16. The usual code with 16 |
| Decision | It becomes the default at the numbers of rows where it wins on both texts |

## Evidence

- [The kernel](../../modules/apple-m5-pro/qwen4/compute/src/recurrent.metal), with `SHORT_CODE`, and [the comparison](../../modules/apple-m5-pro/qwen4/compute/examples/verify_pass/short.rs)
- The tests of [the step](../../modules/apple-m5-pro/qwen4/compute/tests/recurrent.rs) and of [the whole pass](../../modules/apple-m5-pro/qwen4/compute/tests/verify.rs). In the emulation of the GPU on Linux every bit is equal at 1 to 16 rows, in chains and trees, with 4, 8 and 16 SIMD groups. A copy of the kernel that drops one term fails.
- **Missing.** Every run on a device, and the size of the compiled code.

## History

- 2026-12-25 · Opened before any run on a device.

## Next step

Time the arms on the Mac mini in the turn of [issue #139](https://github.com/ddonofrio/lwie/issues/139).
