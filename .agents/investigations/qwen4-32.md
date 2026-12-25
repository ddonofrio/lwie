# QWEN4-32 · Does a block run faster as few fused dispatches than as many small ones?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, the dense part of the 40 blocks · **Opened.** 2026-12-24

## Reason

[Issue #80](https://github.com/ddonofrio/lwie/issues/80), bet 4 of the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54): about 10 chained dispatches in a block cost less than the 21 that Splash runs, by about 1 ms in a cycle.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's captured cycle takes 1.8 to 2.0 ms more than its kernels back to back, with 853 dispatches in the trunk ([pull request #72](https://github.com/ddonofrio/lwie/pull/72)) |
| Mechanism | At a wait the cores run dry before the next dispatch starts, and a small dispatch does not fill them again. Work that goes into a large product costs almost nothing: the scale of a stream is one factor for all its values, so the product runs first and takes the scale afterwards, and the trained norm multiplies a weight once for all rows. Competing explanation: a fused kernel holds more state and reads its inputs again in every group, which costs what the wait saves |
| Prediction | At one row `split` takes at least 0.8 ms more than `fused`, 2.5 µs for each of its 323 further links. `splash` takes 0.2 to 0.6 ms more for 81 links |
| Limit of the gain | `free`, the fused work without waits |
| Control | `fused` against its repeat |
| Inputs | The weights of the real file, random streams, put back before every command |
| Invariants | The mixes agree with the reference within 1e-5 for rows in f32. In the matrix units the root mean square of the error is within 5e-3. The three cuts give the same last row, up to rounding |
| Falsifier | `split` is not slower than `fused` |
| Measurement | GPU time of one command over the 40 blocks and the output mix. A read of 64 MB before each command clears the caches. A visit is one unmeasured command and the median of three. Every arm runs in all 12 rounds, in mirrored orders, at 1, 2, 4, 8 and 16 rows |
| Decision | A difference counts if its median exceeds five times the median of the repeat's and all rounds agree in its sign. A fusion stays where it wins. `splash` against `fused` decides on the norm inside the first product, and `split` against `splash` on the rest. The gain reported against Splash is `splash` less the better of `fused` and `once`. `once` becomes the default at the numbers of rows where it wins. The run of `mixes` sets the unit, the threads and the order of the runs for each half. It also times the second half when it stores the mixed row in BF16, a cost that [QWEN4-31](qwen4-31.md) leaves open |

The arms:

| Arm | A mix | Output of a mixer or of the experts | Links |
| --- | --- | --- | ---: |
| `fused` | `mix_down`, `mix_up` | One product that adds into the streams | 411 |
| `once` | As `fused`, with the scales computed by groups of their own inside `mix_down` and applied in `mix_up` | As `fused` | 411 |
| `splash` | A norm that adds the output before it, then the two products with the arithmetic around them | A product | 492 |
| `split` | Norm, product, activation, product, gates | A product, then an add | 734 |
| `free`, `split-free` | As `fused` and `split`, without waits | | |

A link is a wait for what came before. Products that do not depend on each other, such as the inputs of a mixer, share one link in every arm.

**`splash` is an arm that the ticket did not ask for.** Splash runs no dispatch that only adds, so `split` cuts finer than Splash ([comment in issue #54](https://github.com/ddonofrio/lwie/issues/54#issuecomment-8039518894)). `splash` cuts the mixes as Splash does, with LWIE's kernels.

**`once` tests the competing explanation.** In `fused` each of the 33 groups of `mix_down` reads all the streams again for the same four scales, 17 MB in a mix of 16 rows beside a matrix of 2.3 MB. The caches may hide it. In `once` the second kernel pays instead: each of its groups computes the low-rank rows. The [review of pull request #109](https://github.com/ddonofrio/lwie/pull/109#pullrequestreview-6499443589) asked for this arm.

**The cost of a further row**, which [issue #130](https://github.com/ddonofrio/lwie/issues/130) asks for, has a mode of its own, `rows`: the 80 mixes of the blocks at 1, 2, 4, 8 and 16 rows, all in turn in each round. Read in the code, no group of the mixes works through the rows alone: in both kernels the lanes of every group share the arithmetic of every row. What grows with the rows without need is the reading of the streams for the scales in `each`. `shared` is `once` with the choices of `each`, so the two differ only in where the scales are computed, and their bits have to be equal.

**`whole` is the second round.** One token through the 40 blocks needs 318 MB of the mixes' weights, about 1.0 ms at the memory's stated bandwidth, and the 80 mixes take 1.85 ms. With 159 waits at the average cost of a wait in this chain, 3.8 µs, the waits are about 0.6 ms of the 0.8 between them. *An estimate.* So `whole` runs a mix in [one dispatch](https://github.com/ddonofrio/lwie/blob/e25d76619992834c95cddf9f9b8f6c5a9506960a/modules/apple-m5-pro/qwen4/compute/src/whole_mix.metal), whose groups wait for each other by polling:

| Arm | Stages in the dispatch | Links |
| --- | --- | ---: |
| `whole` | The scales with the add of the last output, the first half, the second half | 330 |
| `whole-each` | The two halves. Every group of the first computes the scales, and the products add into the streams | 330 |
| `whole-no-preload` | As `whole`, but the groups of the second half wait before they read their weights | 330 |

The prediction: `whole` takes at least 0.2 ms less than the better of `each` and `given` over the 80 mixes at one row. If `whole-no-preload` is level with `whole`, the early reads go. If no form wins at a number of rows, the halves stay there. The runs were the modes `whole` and `chain` of commit e25d766. The forms lost, so they are only there.

**`place` looks for 0.6 ms.** In the pass of [issue #88](https://github.com/ddonofrio/lwie/issues/88), timed by parts, the mixes take 2.43 ms at one row, 2.95 at 4 and 3.12 at 8, 0.6 to 0.7 more than the 80 mixes alone. Three causes are possible:

| Cause | What would show it |
| --- | --- |
| The timing. The engine gives each half a command of its own, 162 in all, and 0.6 ms is 3.7 µs for each | The mixes alone take as much more in such commands, and the chain less the same chain without mixes does not |
| The streams. In a pass the dispatch before has just written them, and alone nothing writes them | The mixes take more after a dispatch that rewrites the streams, beyond the time of that dispatch |
| The neighbours: caches and page tables that hold their matrices, and their tails | Only the chain less the same without mixes takes more |

The 0.6 ms hardly changes with the rows, which speaks for the first. The sum of all parts of a pass, only 0.2 to 0.3 ms above the whole pass, speaks against it.

**`splits` gives the first half more groups.** Its 260 outputs make 9 groups in the matrix units, for 16 cores. Alone in a chain its 80 products take 1.26 ms at 4 rows and Splash's 0.88, whose kernel also spreads the inputs over up to 8 groups. Both times come from the thread of [issue #120](https://github.com/ddonofrio/lwie/issues/120). With the scales computed once, the second half sums the streams anyway, so a group can take one or two of the four streams of its outputs at no cost for a later sum. That makes 18 or 36 groups. The prediction: at 4 and 8 rows the 80 mixes take 0.2 to 0.4 ms less. The falsifier: no arm is 0.05 ms ahead in both halves of the rounds. At two rows the registers already have 65 groups, so nothing should change there.

**Left out.** The routed experts, the recurrent step, the attention and the index. Copies of the rows that they read and write stand in for the recurrent step and the attention. The activation between the shared expert's products belongs to the kernel of the experts, so no arm runs it.

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/stream_mix.metal) and [their Rust side](../../modules/apple-m5-pro/qwen4/compute/src/stream_mix.rs)
- Tests: [the two halves against the formulas](../../modules/apple-m5-pro/qwen4/compute/tests/stream_mix.rs), and [the check on rows of the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/stream_mix.rs)
- [The timing program](../../modules/apple-m5-pro/qwen4/compute/examples/block_chain/chain.rs) and [the parts that only the other cuts run](../../modules/apple-m5-pro/qwen4/compute/examples/block_chain/parts.metal)
- **Checks on the Mac mini.** The device tests and the four modes of the stage check pass on the real model, and the kernels without the norm fail.

### Times of the mixes

The first runs, 24 December 2026, at 25706a8 for the halves and f0b9179 for the rest. GPU milliseconds, medians of 12 rounds, both runs of each program. The halves ran once, in 8 rounds. An almost empty command took 0.012 to 0.014 ms, so the read that clears the caches does not fall into the times. The repeated arm differed by at most 0.024 ms. Swap did not change.

The 80 mixes, down and up in a chain. `shared` is `once` with the choices of `each`:

| Rows | `each` | `once` | `shared` |
| ---: | ---: | ---: | ---: |
| 1 | 1.844, 1.866 | 1.887, 1.882 | 1.937, 1.949 |
| 2 | 2.211, 2.216 | 2.096, 2.102 | 2.256, 2.260 |
| 4 | 2.466, 2.455 | 2.321, 2.318 | 2.313, 2.318 |
| 8 | 2.739, 2.742 | 2.394, 2.389 | 2.386, 2.388 |
| 16 | 4.490, 4.484 | 2.649, 2.658 | 3.300, 3.312 |

Choices for the halves: every group shape of `choices()` in `block_chain/run.rs` ran in one run. In registers the first half is fastest in groups of 8 SIMD groups (`each`) or 4 (`once`) with 32 parts, at one and two rows. From four rows on the matrix units win by 0.4 ms and more, in groups of 16 or 32. The second half changes to the matrix units at four rows, by 0.05 to 0.2 ms. Storing its row in BF16 changed nothing beyond 0.01 ms.

### Times of the chain

The dense part of the 40 blocks:

| Rows | `fused` | `once` | `splash` | `split` | `free` | `split-free` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.281, 7.335 | 7.260, 7.262 | **7.106, 7.148** | 7.514, 7.449 | 5.740, 5.771 | 5.630, 5.654 |
| 2 | 8.395, 8.388 | 8.187, 8.180 | 8.195, 8.173 | 8.393, 8.444 | 6.263, 6.256 | 6.087, 6.097 |
| 4 | 9.724, 9.711 | 9.669, 9.592 | 9.640, 9.643 | 9.992, 9.958 | 6.992, 7.005 | 7.018, 7.031 |
| 8 | 10.228, 10.171 | 9.911, 9.885 | **9.868, 9.822** | 10.262, 10.204 | 7.464, 7.470 | 7.466, 7.478 |
| 16 | 12.914, 12.895 | 10.979, 10.934 | **10.735, 10.684** | 11.202, 11.194 | 8.288, 8.224 | 8.267, 8.264 |

- The prediction for `splash` is wrong. It has 81 more waits than `fused` and is 0.17 ms faster at one row, not 0.2 to 0.6 slower.
- `split` is 0.13 to 0.23 ms slower than `fused` at one row, not the 0.8 predicted.
- All waits of `fused` together cost 1.5 ms at one row and 2.7 at 8, 3.8 and 6.7 µs for each. A further wait costs less than that average, since it stands before or after a small dispatch.
- Against `once`, `splash` is level at two and four rows and faster at one, 8 and 16.

### Second runs: `given`, one dispatch, and the place of the mixes

24 December 2026, at e25d766, both runs of each mode, in the same way. Swap stayed at 725 MB. The tests of both kernels and the stage checks `mixes`, `mixes-given` and `mixes-whole` passed on the Mac mini.

The dense part of the 40 blocks, against `fused` in the same round. The repeat of `fused` was within 0.012 ms, but for one run at 4 rows with 0.07:

| Rows | `fused`, ms | `once` | `splash` | `given` | `whole` | `whole-no-preload` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.31, 7.34 | -0.03, -0.05 | **-0.12, -0.15** | -0.02, -0.01 | +0.42, +0.39 | +0.13, +0.12 |
| 2 | 8.43, 8.44 | **-0.26, -0.23** | -0.22, -0.19 | -0.11, -0.10 | +0.35, +0.35 | +0.10, +0.06 |
| 4 | 9.69, 9.63 | **-0.11, -0.06** | +0.01, -0.04 | -0.11, -0.06 | +1.13, +1.07 | +0.78, +0.78 |
| 8 | 10.18, 10.18 | -0.30, -0.28 | **-0.33, -0.36** | -0.33, -0.34 | +0.83, +0.83 | +0.47, +0.49 |
| 16 | 12.93, 12.95 | -1.97, -1.94 | **-2.18, -2.23** | -2.17, -2.25 | -0.93, -0.98 | -1.32, -1.37 |

- **One dispatch loses to two or three at every number of rows.** The best of its forms and sizes takes 0.19 ms more than `each` over the 80 mixes at one row, 0.17 more than `once` at two rows, and 0.44 more than `once` at 4 and 8. The prediction is wrong.
- **Reading the weights before the wait costs 0.1 to 0.5 ms** against waiting first, so it is no use either. The likely cause of the loss is that waiting groups hold cores and memory bandwidth that the first half needs. *Not tested.*
- Without waits, and with meaningless results, the 80 mixes take 1.32 ms at one row, 1.40 at two, 1.55 at 4 and 1.61 at 8. So the waits hold 0.5 to 0.9 ms, and polling inside one kernel does not get them back.
- `given` never beats both `once` and `splash` by more than the noise.

**Decision.** `splash` moves into the module as `Norm::Before`. In this chain it saves, against the defaults, 0.11 to 0.19 ms at one row, 0.04 to 0.08 at 8 and 0.2 to 0.3 at 16, over the four runs of both sessions. At 8 rows that is within the spread of single rounds, but all four runs agree in the sign.

**`place`**, 81 mixes in milliseconds, two runs:

| | 1 row | 4 rows | 8 rows |
| --- | ---: | ---: | ---: |
| Alone, in one command | 1.895, 1.897 | 2.353, 2.357 | 2.424, 2.426 |
| Alone, sum of commands of their own | 2.205, 2.183 | 2.696, 2.683 | 2.765, 2.748 |
| Alone, streams rewritten before each, less the rewrites | 1.663, 1.672 | 2.192, 2.187 | 2.210, 2.208 |
| The chain less the same without mixes | 1.882, 1.872 | 2.491, 2.564 | 2.602, 2.589 |
| Sum of their commands in the chain | 2.291, 2.268 | 2.713, 2.724 | 2.816, 2.816 |

- **The way of timing explains 0.3 ms**, about half of the 0.6 to 0.7: a command for each half adds 0.29 to 0.34 ms, about 2 µs a command, at any number of rows.
- **The neighbours in the chain** add nothing at one row and 0.14 to 0.21 ms at 4 and 8.
- **Streams just rewritten** do not slow the mixes. They come out 0.16 to 0.23 ms faster.
- 0.1 to 0.3 ms of the figure in the pass stay without an explanation. The routed experts and real data are the parts that this chain lacks.
- So the mixes of a real pass take less than the parts of issue #88 say. In the chain in one command they cost 1.9 ms at one row, 2.5 at 4 and 2.6 at 8.

### Third runs: more groups in the first half

25 December 2026, at 845bb96. The tests, `mixes`, `mixes-before` and the forms with split streams pass on the Mac mini, and `mixes-unnormed` fails as it has to. Swap stayed at 653 MB.

The 80 mixes with the scales computed once, in milliseconds, two runs of 12 rounds. The change is the median of the paired differences, and the repeat of the module's choice was within 0.007 ms:

| Rows | Until now, one group for the four streams | Fastest | Its form | Change |
| ---: | ---: | ---: | --- | ---: |
| 2 | 2.096, 2.101 | 2.054, 2.055 | Registers, 4 SIMD groups in 16 parts, 2 groups | -0.04, -0.04 |
| 3 | 2.316, 2.318 | 2.121, 2.120 | Matrix units, 8 SIMD groups, 4 groups | -0.20, -0.20 |
| 4 | 2.322, 2.331 | 2.115, 2.121 | The same | -0.21, -0.21 |
| 6 | 2.387, 2.398 | 2.180, 2.177 | The same | -0.21, -0.22 |
| 8 | 2.398, 2.401 | 2.292, 2.296 | The same | -0.11, -0.10 |

- **The prediction holds** at 3 to 6 rows, and at 8 rows the gain is half of it. These forms are the default now. Larger groups lose, also when they are split.
- In the chain of the dense parts, with `once` before this change, `splash` stays ahead at one row (0.10 ms) and at 16 (0.28). From two to 8 rows the two are within 0.05 ms, 3, 5 and 6 rows included. A split needs the scales computed once, so `once` should now lead there. *Not timed in the chain.*

A last run at b463cb6, with these forms as the module's choice and more sizes, two runs:

| Rows | The module's choice | Fastest | Its form | Change |
| ---: | ---: | ---: | --- | ---: |
| 1 | 1.873, 1.874 | 1.781, 1.774 | Registers, 4 SIMD groups in 8 parts, 4 groups | -0.10, -0.09 |
| 2 | 2.046, 2.050 | 2.045, 2.043 | The same | 0.00, 0.00 |
| 4 | 2.120, 2.119 | The module's | Matrix units, 8 SIMD groups, 4 groups | |
| 8 | 2.287, 2.280 | The module's | The same | |
| 16 | 2.660, 2.658 | 2.516, 2.515 | The same size, 2 groups | -0.15, -0.14 |

- At one row `each` took 1.84 to 1.86 ms in every session, so `once` now leads there too, by 0.06 to 0.08. *From separate programs, not paired.* `Norm::Once` is the default at every number of rows. Its device tests and the check `mixes` pass on the Mac mini at d8b23a2.

### Causes of the first failed checks

| Check | Cause, against sums in f64 on the real model |
| --- | --- |
| Adds into the streams | The check took the rounding of the mix for that of the product, which rounds from two rows on. Under a bound derived from that rounding the error uses at most 0.58 of it |
| One mixed value in registers, 3.1e-5 of its row's size | The value is 40 times that size. The kernel is 1.4e-5 from the sum in f64 and the scalar reference in f32 is 1.8e-5 from it, on the other side |
| Equal bits of `each` and `shared` | Fast math does not keep them at two rows. No part of the engine needs them, so the test is gone |

## History

- 2026-12-24 · Opened with the kernels, their tests and the protocol. The kernel sources ran as C++ on a CPU, with coroutines for the lanes and a stand-in for the matrix units, and matched the formulas in f64. No device has run them.
- 2026-12-24 · Added the arm `once` and 16 rows after the review, before any run. Both forms matched the formulas in the same emulation.
- 2026-12-24 · Took the larger groups, the spread runs and the loads of a run at a time from the dense products (QWEN4-31), and an output in BF16, before any run. 26 combinations matched the formulas in the emulation.
- 2026-12-24 · The test of the matrix units failed in a second emulator, with a largest error of 5.7e-2 of the root mean square against a limit of 5e-2. The limit was wrong, not the kernel. A model in f64 that only rounds the rows to BF16 and the weights to FP16 gives the same 5.6e-2 at 8 rows and 5.7e-2 at 11 and 16. There a gate's sum of 0.88 comes from terms whose sizes add up to 167, so rounding moves it by 0.20. Each value now has its own bound: its gates may move by 1/16, a chosen figure. Rounding alone reaches a third of it. Wrong columns, swapped streams and a lost run still fail. A single wrong gate in a whole pass is seen a little less often than before, 50% against 60%.
- 2026-12-24 · Added the mode `rows` and the arm `shared`. The second kernel now rounds the activation as the first does, so both places for the scales give the same bits in the emulator. Whether the device's fast math keeps them equal is for its test to show.
- 2026-12-24 · First runs on the Mac mini. `once` became the default from two rows on. `splash` beat the fused chain, so the arm `given` was added: it adds the output in a small dispatch as `splash` does, but leaves only the scales there and no normed copy of the streams.
- 2026-12-24 · Added the arms with a mix in one dispatch, before any run. In the emulator they agree with the halves in 6 mixes in a row, also when the groups run from last to first, so that groups leave their parts to others. That emulation found a read of a mark after its next write, now behind a barrier.
- 2026-12-24 · Second runs. One dispatch lost everywhere and left the code. The norm of `splash` moved into the module, off by default until the whole pass confirms its gain. `place` explained half of the 0.6 ms by the way of timing.
- 2026-12-25 · Third runs. The first half spreads its streams over two or four groups at every number of rows, and `once` is the default at one row too.
- 2026-12-25 · Paired `each` with `once` at one row in one program, over the 80 mixes at `d8b23a2f`: `each` 1.858 and 1.854 ms, `once` 1.783. So `once` is 0.07 ms faster there too, as the separate runs had said.
- 2026-12-25 · In whole passes `Before` saved -0.10, -0.31, -0.26 and -0.14 ms at 1, 4, 8 and 16 rows, at `11dffa66`. With mixers and experts that write plain rows it saved -0.05, -0.19, -0.11 and 0.16. The [mixes in short code](qwen4-68.md) save more at every size, 0.77 to 0.93 ms at 16 rows.

## Next step

Time `Before` with plain rows at 16 rows against the mixes in short code.
