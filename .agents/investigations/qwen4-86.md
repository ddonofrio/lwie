# QWEN4-86 · Do the routed experts run faster from Splash's order of the codes?

**Status.** Open · **Stage.** Written · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, replies of 1 to 8 rows and prompt chunks of 64 to 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #193](https://github.com/ddonofrio/lwie/issues/193). [QWEN4-81](qwen4-81.md) found Splash's first product of a prompt 5% to 10% faster than ours, by a fixed time for each threadgroup, and ruled out the table of code pairs and the decode of the scales.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 256 rows gate and up take 0.694 ms for a block and chunk, and Splash's 0.616. At 2,048 rows, 3.266 and 3.050 |
| Mechanism | Splash keeps 64 outputs side by side for each 32 inputs, 16 bytes each. Our store keeps 32 outputs for each 64 inputs, 32 bytes each. So the threadgroups of two neighboring sets of 32 outputs share a stretch of 1,024 bytes in Splash, and a lane finds the bytes of one step nearer together. Competing explanation: the difference lies in the code that the compiler makes, and then the order changes nothing |
| Prediction | `wide` takes 5% or more off gate and up of a prompt at 256 to 2,048 rows. No prediction for replies |
| Control | `Layout::Tiles`, in the same process and command order |
| Invariants | Every bit of the result. The store keeps its number of slots |
| Falsifier | Gate and up of a prompt gain less than two equal arms differ |
| Measurement | `prompt_experts` with `@wide` beside the control and Splash's kernels, then `expert_step_time` over the chain of 40 blocks with every expert in memory and with missing ones. If one gains, whole prompts and replies with `plain_step --wide` |
| Decision | The order goes in if prompts or replies gain in the whole and neither loses |

## Evidence

- **A missing expert pays no extra byte for the order (count).** The device already rewrites the 1,114,112 bytes of gate and up from the order of the file, which is a third one. `wide` has the same loads and stores of 8 bytes, to other addresses. An expert that runs from the staging memory runs in the order of the file, as before.
- `arrange` and the kernel that rewrites agree on every byte ([the test](../../modules/apple-m5-pro/qwen4/compute/tests/expert_slots.rs)), in the emulator.
- The kernels of a prompt and of the chained pass give the same bits from both orders, in the emulator ([prompt](../../modules/apple-m5-pro/qwen4/compute/tests/prompt_experts.rs), [reply](../../modules/apple-m5-pro/qwen4/compute/tests/expert_forms.rs)).

## History

- 2026-12-25 · Opened with the order written and no time measured.
- 2026-12-25 · First run on the Mac, at `ae64fbfa`. Every test passes and every bit is equal. Gate and up of a prompt take 0.382 ms with `wide` against 0.401 at 64 rows, 0.664 against 0.686 at 256 and 3.236 against 3.262 at 2,048. Splash takes 0.376, 0.614 and 3.052. A reply loses at one row: 0.053 ms of 40 blocks with every expert in memory, and 0.07 with missing ones, in both visits. At 4 and 8 rows it is level.
- 2026-12-25 · New hypothesis. At one row a lane reads the 32 bytes of a run, and `wide` keeps them in two places 1,024 bytes apart. `broad` keeps 64 rows side by side with those 32 bytes together. If the prompt gains because neighbors share a stretch of memory, `broad` keeps that gain, and replies are level with the control.

## Next step

`broad` on the Mac.
