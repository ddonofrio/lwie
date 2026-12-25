# QWEN4-65 · What does a pass pay for changing from one kernel to the next?

**Status.** Open · **Stage.** Prototype · **Scope.** Whole passes of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, 1, 4 and 8 rows · **Opened.** 2026-12-25

## Reason

[Issue #160](https://github.com/ddonofrio/lwie/issues/160). In [QWEN4-51](qwen4-51.md) eight copies of one dense kernel that take turns cost up to 6 µs a dispatch, and the order of a pass costs the projections 0.58 ms at four rows. A pass of one row has 522 dispatches of many kernels, and most kernels return only in the next block.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The expert products take 2.75 to 2.80 ms in the step and 2.33 alone at one row, with 0.4 unexplained ([QWEN4-36](qwen4-36.md)). The mixes and the recurrent step also take longer in the pass than alone |
| Mechanism | The code of a kernel leaves a cache of limited size, likely that of the instructions, before the kernel runs again. Loading it takes time at each change |
| Competing explanation | The weights or the rows that a dispatch reads are farther away in a pass than in a chain of one kernel. Or a kernel takes longer beside its neighbours in the same group of dispatches |
| Prediction | An estimate, no finding: the pass by kernel takes 1 to 2 ms less at four rows, and 0.5 to 1.5 less at one |
| Control | The replay of the finished pass in its own order, twice |
| Inputs | Trees after 800 tokens of a code text, 64 passes for each size, every expert in the store |
| Invariants | The same dispatches and barriers in every order, and the same dispatches side by side. The variants of the kernels give the bits of the usual ones |
| Falsifier | Under 0.3 ms between the two orders at one row and at four. Then the work ends here |
| Measurement | `verify_pass kernels`: device time of each replay less that of `as run` in the same pass, the arms in rotated and mirrored order, mean with its standard error |
| Decision | A kernel changes only where the whole pass gains |

## Arms

| Arm | What it tells |
| --- | --- |
| `as run`, `again` | The control and the noise |
| `by kernel` | All groups with the same kernels one after another. The difference is the pool |
| `in blocks` | The blocks in their order, and `by kernel` inside each. It tells whether the number of changes counts or how far apart the uses of a kernel are |
| `apart`, `apart, by kernel` | A barrier after every dispatch, so that nothing runs side by side. The same comparison without the effect of the neighbours |
| `no empty` | The pass without its dispatches of no threadgroup, two in each block when no expert is missing. Only a replay knows them before, so this is a ceiling |
| `warm 1`, `warm 20`, `warm 40` | That many threadgroups of the next kernel already run beside the dispatch before it. It tells whether its code can come early. The expert step takes no part, because its kernels count their threadgroups |
| `small`, `small, by kernel` | Every library compiled with `MTLLibraryOptimizationLevelSize`. By kernel, the cost of slower code shows without the changes |
| `lean` | The expert passes without the forms in registers that no tile takes, because the matrix units have those tiles |
| `lean, one down` | Also with one copy of the product of down in a chained kernel, where the usual one has two |
| `lean, one row` | Also without the forms for more than one row, so for passes of one row only |

The expert step was the only place with code of forms that are off. The mixes and the dense products leave theirs out when they compile.

## Results

None yet. The replays and variants pass their tests in the Linux emulation: the same numbers of dispatches and barriers in every order, and the same bits from every variant. The emulation says nothing about time.

## Evidence

- Code: [the orders](../../modules/apple-m5-pro/qwen4/compute/src/order.rs), `Engine::replay`, `Command::hold` and `Device::compile_variants` of [the device layer](../../modules/apple-m5-pro/qwen4/compute/src/metal/mod.rs), and [the program](../../modules/apple-m5-pro/qwen4/compute/examples/verify_pass/kernels.rs)
- [How to run it](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#time-the-verify-pass)
- **Missing.** Any time on the device. The law of the cost comes from `kernel_change`, which belongs to [QWEN4-51](qwen4-51.md). It shows that the bytes of code decide and not the number of kernels: a dispatch of 16 threadgroups gains 0.11 µs with four kernels of 64 statements in turn, and 1.61 with four of 256. That favours the arms with less code.

## History

- 2026-12-25 · Opened, with the replays and the first variants written.

## Next step

`verify_pass kernels` on the Mac mini, about 5 minutes.
