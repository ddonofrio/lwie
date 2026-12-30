# QWEN4-71 · Do the dispatches of a pass lose time because they end on few cores?

**Status.** Rejected · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, passes of 1 to 16 rows · **Opened.** 2026-12-25

## Reason

[Issue #161](https://github.com/ddonofrio/lwie/issues/161). The first half of a mix gained up to 0.2 ms over 80 mixes when its 9 threadgroups became 36 or more ([QWEN4-32](qwen4-32.md)), and the route gained from 64 threadgroups ([QWEN4-56](qwen4-56.md)). The other dispatches had no such review.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 4 and 8 rows the gates of a recurrent block are 2 threadgroups of 512 threads, encoded behind 384 of the large product. The recurrent step has 32 threadgroups, and the n-gram sum one for each row |
| Mechanism | Threadgroups start in the order of the commands. The last ones to start decide when the stage ends, and long ones that start last leave the other cores idle. Competing explanation: the GPU keeps more threadgroups on each core than it runs at full speed, so the small product fills gaps and the order changes nothing |
| Prediction | With the small product first, a pass of 4 or 8 rows takes 0.05 ms less or better over its 30 recurrent and 10 attention blocks. The parted sum saves less than 0.02 ms, because it runs once |
| Limit of the gain | The measured wait between these products and what reads them ([issue #54](https://github.com/ddonofrio/lwie/issues/54#issuecomment-8049832551)): 0.17 to 0.20 ms at 1 row, 0.26 to 0.44 at 4. An order can only remove part of it |
| Control | The usual kernels, twice in the same program |
| Inputs | Trees over a code text and a prose text, each expert in memory |
| Invariants | The order and the parted sum keep every bit. The wider recurrent step stays within the limits of its test |
| Falsifier | A candidate saves less than the two equal arms differ, or its sign changes between the texts |
| Measurement | `verify_pass grids`: every arm runs each pass, in a rotating and mirrored order, 64 passes at 1, 2, 4, 8 and 16 rows. `core_groups` before it: the time of 1 to 256 threadgroups of equal work |
| Arms | Small products first. The n-gram sum in 4 threadgroups. The recurrent step with 16 SIMD groups. The first half of a mix in short code with 8 and 16 SIMD groups, the second with 4, 8 and 16, both halves with 8, and both also at 1 and 2 rows. The second half in registers with a loop over its runs. All together |
| Decision | A candidate goes on at the numbers of rows where it wins on both texts. The recurrent step also needs `stage_check recurrent` on the real model |

## Evidence

- [The dispatches, what a core holds, and the times of every candidate](../../modules/apple-m5-pro/qwen4/grids.md)
- [The mixes in short code and their splits](../../modules/apple-m5-pro/qwen4/dense-products.md#the-mixes)
- [The comparison](../../modules/apple-m5-pro/qwen4/compute/examples/verify_pass/short_mixes.rs) and [the timing of a core](../../modules/apple-m5-pro/qwen4/compute/examples/core_groups.rs). The arms that lost ran at `41289794`, and the splits of the mixes at `c0759c0d`
- Raw tables on the Mac mini in `~/lwie-grids-results`: `cores.tsv`, `grids-0.tsv`, `grids-1.tsv`, `splits-0.tsv`, `splits-2.tsv` and `splits-3.tsv`

The prediction failed. The small product first saved between -0.09 and 0.07 ms, as much as two equal arms differ. The first half of the mechanism may still hold, but the wait is too short to show. The text files hold about 1,060 tokens, so the runs had 64 passes and not the 128 first planned.

The mixes in short code saved time at every number of rows on two code texts and two of prose. At 1 and 2 rows this moves them from registers to the matrix units, so the engine now rounds the rows of the mixes there too.

Both marks pass with the short mixes and without them. First choices and odds shared with Splash over 4,096 positions, in percent, with marks of 94.51 and 95.07:

| Mixes | Commit | 1 row | 2 rows | 4 rows | 8 rows |
| --- | --- | --- | --- | --- | --- |
| Longer | `c0759c0d` | 95.87, 96.22 | 95.70, 96.08 | 95.34, 96.03 | 95.97, 96.11 |
| Short | `e9767919` | 95.95, 96.30 | 95.83, 96.16 | 95.61, 96.10 | 95.51, 96.12 |

Passes of 16 rows were not scored.

## History

- 2026-12-25 · Opened before any run on a device.
- 2026-12-25 · Before the run, added mixes in short code at 1 and 2 rows, because issue #160 had measured that a change of kernel costs time in a pass.
- 2026-12-25 · Two rounds on the Mac mini. The grids lost, and the short mixes won at every size.
- 2026-12-25 · Shared kernels for the mixes (`cd7f231c`: one copy of the product of down, or one of each) timed at 1, 2, 4 and 8 rows on two texts. None beats the usual short code in both texts. Device ms less than the longer code, usual against one of each: 0.15/0.46/0.65/0.72 against 0.17/0.42/0.75/0.72 on one text, 0.13/0.48/0.68/0.70 against 0.07/0.36/0.58/0.72 on the other. Equal arms differ by up to 0.07. They stay out. Tables in `~/lwie-grids-results/shared-0.tsv` and `shared-2.tsv` on the Mac mini. That commit is no longer on a branch. The maintainer keeps it in a bundle.

## Next step

None for the grids.
