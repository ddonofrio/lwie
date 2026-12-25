# QWEN4-68 · Do the dispatches of a pass lose time because they end on few cores?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 16 rows · **Opened.** 2026-12-25

## Reason

[Issue #161](https://github.com/ddonofrio/lwie/issues/161). The first half of a mix gained up to 0.2 ms over 80 mixes when its 9 threadgroups became 36 or more ([QWEN4-32](qwen4-32.md)), and the route gained from 64 threadgroups ([QWEN4-56](qwen4-56.md)). The other dispatches had no such review.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 4 and 8 rows the gates of a recurrent block are 2 threadgroups of 512 threads, encoded behind 384 of the large product. The recurrent step has 32 threadgroups, and the n-gram sum one for each row |
| Mechanism | Threadgroups start in the order of the commands. The last ones to start decide when the stage ends, and long ones that start last leave the other cores idle. Competing explanation: the GPU keeps more threadgroups on each core than it runs at full speed, so the small product fills gaps and the order changes nothing |
| Prediction | With the small product first, a pass of 4 or 8 rows takes 0.05 ms less or better over its 30 recurrent and 10 attention blocks. The parted sum saves less than 0.02 ms, because it runs once |
| Limit of the gain | The measured wait between these products and what reads them ([QWEN4-50](qwen4-50.md)): 0.17 to 0.20 ms at 1 row, 0.26 to 0.44 at 4. An order can only remove part of it |
| Control | The usual kernels, twice in the same program |
| Inputs | Trees over a code text and a prose text, each expert in memory |
| Invariants | The order and the parted sum keep every bit. The wider recurrent step stays within the limits of its test |
| Falsifier | A candidate saves less than the two equal arms differ, or its sign changes between the texts |
| Measurement | `verify_pass grids`: every arm runs each pass, in a rotating and mirrored order, 64 passes at 1, 2, 4, 8 and 16 rows. `core_groups` before it: the time of 1 to 256 threadgroups of equal work |
| Arms | Small products first. The n-gram sum in 4 threadgroups. The recurrent step with 16 SIMD groups. The first half of a mix in short code with 8 and 16 SIMD groups, the second with 4, 8 and 16, both halves with 8, and both also at 1 and 2 rows. The second half in registers with a loop over its runs. All together |
| Decision | A candidate goes on at the numbers of rows where it wins on both texts. The recurrent step also needs `stage_check recurrent` on the real model |

## Evidence

- [The table of the dispatches and the candidates](../../modules/apple-m5-pro/qwen4/grids.md)
- [The comparison](../../modules/apple-m5-pro/qwen4/compute/examples/verify_pass/grids.rs) and [the timing of a core](../../modules/apple-m5-pro/qwen4/compute/examples/core_groups.rs)
- [The device tests](../../modules/apple-m5-pro/qwen4/compute/tests/verify.rs), in the emulation of the GPU on Linux
- **Missing.** Every run on a device.

## History

- 2026-12-25 · Opened before any run on a device.

## Next step

Time the arms on the Mac mini.
