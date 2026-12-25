# QWEN4-51 · Do LWIE's dense products lose to Splash's from 4 rows, and would BF16 rows close the gap?

**Status.** Confirmed · **Stage.** Device test · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels and whole passes · **Opened.** 2026-12-24

## Reason

[Issue #120](https://github.com/ddonofrio/lwie/issues/120), step 1, from [issue #54](https://github.com/ddonofrio/lwie/issues/54). [QWEN4-31](qwen4-31.md) timed LWIE's products alone and compared them with Splash's figures from another program. The comparison from 4 rows on is an estimate.

## Explanation

| Field | Record |
| --- | --- |
| Observation | LWIE's projections take 5.16 ms at one row and 7.06 at 8, at once. In Splash's profile the same dispatches rise 0.7 ms from one to 8 rows, each alone. The design estimates that LWIE is about 0.6 ms behind at 4 rows |
| Mechanism | Splash gives its matrix units rows in BF16. LWIE's kernels read f32 and round. Competing explanations: Splash's order of the weights or its split of the work is better, or the two programs measured different things |
| Prediction | LWIE is level or ahead at 1 and 2 rows. Splash is ahead from 4 rows by 0.3 to 1 ms over the projections, and LWIE's kernels over BF16 rows close at least half of that |
| Limit of the gain | Reading the same bytes, an arm of the same run |
| Control | Splash's kernels at `4250b866`, from the library of its own build. LWIE's first arm repeated gives the noise |
| Inputs | Splash's two kernels for a dense matrix: up to 2 rows `gguf_column_a` (`linear_gguf_column.metal:178`), from 3 `gguf_matrix_a_m16` (`linear_gguf_matrix.metal:357`), and their f32 outputs for the head. Which one runs, and in how many parts, follows `bf16Projection` (`KernelSelection.cpp:282`), `columnSplits` (`:87`) and `matrixSplits` (`:131`) for 16 cores. Its own `gguf_repack` orders the weights of the real file. Both engines multiply the same random rows, all of them exact in BF16 |
| Invariants | Splash's products are within 5e-3 of f32 sums, as a root mean square for each row |
| Falsifier | LWIE's arm over f32 rows is within the noise of Splash's, or ahead, from 4 rows on |
| Measurement | As in QWEN4-31: GPU time of one command, at once and with a wait between each two products, 12 rounds in mirrored orders, two runs. The kernels over BF16 rows are chosen in a screen of four rounds and timed again in new rounds |
| Decision | A gap counts if its median exceeds five times the median of the repeated arm's and all rounds agree in its sign. If BF16 rows close part of it, steps 2 to 5 of the issue follow. If they do not, the difference between the kernels is the next question |

What the comparison leaves out:

- The matrices that Splash keeps as F32 or BF16, which it runs with other kernels: the router and the index. The four inject rows of each down matrix too, so both engines run 256 of its 260 outputs.
- Splash's combined dispatches. In a pass it runs queries with alpha and beta, and queries with keys and values, in one dispatch (`gguf_column_fused`, `gguf_matrix_fused_m16`), and parts of the stream mixes with the product (`_l`, `_u`). Here each matrix is a dispatch of its own in both engines. So a chain here has more waits than either engine's pass.
- Outputs differ as in the engines: LWIE writes f32, and Splash BF16 except for the head.

## Evidence

- [The paired mode](../../modules/apple-m5-pro/qwen4/compute/examples/dense_time/run/paired.rs) and [Splash's side of it](../../modules/apple-m5-pro/qwen4/compute/examples/dense_time/run/splash.rs)
- [Commands](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#time-the-dense-products)

- [The rows and the kernels that write and read them](../../modules/apple-m5-pro/qwen4/dense-products.md#rows-in-bf16), step 2 of the issue
- [The timing of whole passes](../../modules/apple-m5-pro/qwen4/compute/examples/verify_pass/bf16.rs), step 4. For step 3, `block_chain` in the mode `mixes`, `recurrent_step` and `attention_time` have an arm that writes BF16

## Results

The Mac mini, 24 December 23:59 to 25 December 01:00 UTC. GPU milliseconds, medians of 12 rounds unless a table says otherwise, swap flat.

**The falsifier did not hold.** Splash's kernels are faster from two rows in a chain and from four at once. With BF16 rows and the decoding below, LWIE is level or ahead at once, and more than half of the gap in a chain is gone. The engine takes these kernels from three rows on.

### Against Splash's kernels

The projections, in the order of a pass. *First* is LWIE before this work (fe0fbac), and the other columns come from one later run (0bf54ae). The repeated arm differed by at most 0.04 ms.

| Rows | Order | First | f32 rows | BF16 rows | Splash | Read |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | at once | 5.160 | 5.131 | 5.169 | 5.235 | 5.075 |
| 2 | at once | 5.671 | 5.381 | 5.634 | 5.365 | 5.064 |
| 4 | at once | 6.767 | 6.478 | 5.861 | 5.890 | 5.060 |
| 8 | at once | 7.388 | 6.982 | 5.818 | 6.031 | 5.059 |
| 16 | at once | 8.155 | 7.786 | 6.067 | 6.223 | 5.070 |
| 1 | chain | 6.571 | 6.394 | 6.379 | 6.453 | 5.850 |
| 2 | chain | 7.651 | 7.212 | 7.415 | 6.896 | 5.883 |
| 4 | chain | 9.347 | 8.694 | 7.661 | 6.791 | 5.843 |
| 8 | chain | 9.518 | 8.829 | 7.757 | 6.915 | 5.855 |
| 16 | chain | 10.539 | 9.978 | 8.283 | 7.247 | 5.844 |

The projections and the head in a chain take 7.771, 8.813, 9.224, 9.365 and 9.838 ms over BF16 rows, and 7.864, 8.415, 8.351, 8.521 and 8.743 with Splash's kernels. In that part of the run some rounds at 4, 8 and 16 rows took up to 2.8 ms more than the median in every arm, for no known cause.

The families in a chain, LWIE over BF16 rows · Splash:

| Family | 1 row | 2 rows | 4 rows | 8 rows | 16 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q5_K 2,048 to 12,288 | 1.863 · 1.881 | 2.118 · 1.983 | 2.213 · 2.015 | 2.351 · 2.087 | 2.618 · 2.196 |
| Q8_0 4,096 to 2,048 | 1.277 · 1.307 | 1.319 · 1.327 | 1.332 · 1.359 | 1.336 · 1.369 | 1.370 · 1.383 |
| Q8_0 8,192 to 260 | 0.774 · 0.852 | 0.825 · 0.893 | 1.123 · 0.878 | 1.119 · 0.887 | 1.202 · 0.945 |
| Q6_K 256 to 8,192 | 0.652 · 0.687 | 0.705 · 0.744 | 0.732 · 0.729 | 0.761 · 0.755 | 0.824 · 0.808 |
| Q8_0 2,048 to 8,192 | 0.615 · 0.626 | 0.638 · 0.636 | 0.646 · 0.631 | 0.650 · 0.634 | 0.662 · 0.644 |
| Q8_0 2,048 to 512 | 0.573 · 0.612 | 0.614 · 0.643 | 0.652 · 0.674 | 0.644 · 0.680 | 0.686 · 0.719 |
| Q8_0 512 to 2,048 | 0.230 · 0.237 | 0.243 · 0.263 | 0.257 · 0.244 | 0.257 · 0.248 | 0.264 · 0.256 |
| Q8_0 2,048 to 64 | 0.082 · 0.111 | 0.097 · 0.132 | 0.125 · 0.120 | 0.137 · 0.122 | 0.160 · 0.138 |
| Q6_K head | 1.602 · 1.630 | 1.615 · 1.642 | 1.770 · 1.695 | 1.819 · 1.723 | 1.974 · 1.786 |

**Where the gap of 0.87 ms at four rows is.** The projections here hold the 160 matrices of the stream mixes, as Splash's profile counts them. In a pass the engine multiplies those with other kernels ([the mixes](../../modules/apple-m5-pro/qwen4/dense-products.md#the-mixes)).

| Part, at four rows | LWIE less Splash, ms |
| --- | ---: |
| Q8_0 8,192 to 260, first half of the mixes. LWIE's kernel here has 9 groups for 16 cores, and Splash's has 8 parts of the inputs for each output group | +0.245 |
| Q5_K 2,048 to 12,288, the recurrent in-projection | +0.198 |
| The other families together | -0.013 |
| The order of a pass instead of one family after another | +0.44 |

So only the in-projection and the order concern the products of the engine. Splash's groups are smaller there: 384 of 256 threads, each with 32 outputs and the inputs in 8 parts, against 96 with 128 outputs in 2 parts.

### Whole passes

`verify_pass bf16`, trees, at 0bf54ae. Two runs at older commits gave the same signs, and in each run every round agreed.

| Rows | f32 rows | BF16 rows | Difference |
| ---: | ---: | ---: | ---: |
| 2 | 14.747 | 14.870 | +0.12 |
| 3 | 17.387 | 17.111 | -0.28 |
| 4 | 18.401 | 18.019 | -0.38 |
| 6 | 20.941 | 20.023 | -0.92 |
| 8 | 22.203 | 21.017 | -1.19 |
| 12 | 26.340 | 25.014 | -1.33 |
| 16 | 28.421 | 26.832 | -1.59 |

- So BF16 rows start at three rows. Three rows ran apart from the others, at 87f2a40c in a later turn, in four rounds that all agree.
- The passes gain less than the products alone promise: 0.38 ms at four rows against 1.03 in the chain above. The cause is unknown.
- **Fidelity** against Splash, over the texts of the protocol: at 4 rows 95.75% of first choices and 96.22% of the odds, at 8 rows 95.63% and 96.00%. With f32 rows it was 95.65% and 96.00% at 8 rows. The marks are 94.51% and 95.07%.
- The process peaked at 17.97 GB.

**With the short kernels** ([below](#short-code-with-small-groups)), 1171eeb0, four rounds that all agree, the f32 arm of the same run:

| Rows | f32 rows | BF16 rows | Difference |
| ---: | ---: | ---: | ---: |
| 2 | 14.810 | 14.924 | +0.11 |
| 4 | 18.335 | 17.270 | -1.06 |
| 8 | 22.264 | 20.562 | -1.75 |
| 16 | 28.448 | 26.229 | -2.25 |

The process peaked at 18.79 GB with 9,349 expert slots. 

**The fidelity with these kernels passes at every size** (the joined engine at 2480f4b1, with the kernels of 78ba216a, 4,096 positions a size, against Splash):

| Rows | First choices | Odds | First choices shared with one row |
| ---: | ---: | ---: | ---: |
| 1 | 96.17% | 96.18% | |
| 2 | 95.75% | 96.08% | 96.61% |
| 4 | 95.46% | 96.15% | 96.02% |
| 8 | 95.85% | 96.06% | 96.36% |
| Mark | 94.51% | 95.07% | |

One row and 8 rows shared 96.48% before this work.

### The kernels that write the rows

Storing BF16 costs nothing that counts. The recurrent step changed by -0.008 to +0.007 ms, the attention by -0.002 to +0.005 over 12 histories, and the second half of the 80 mixes by -0.009 to +0.013.

### The in-projection

The 30 in-projections in a chain, whose read takes 1.79 ms. The [target of the issue](#the-family-that-rises-most) is 2.09 ms.

| Arm | 3 rows | 4 rows | 8 rows | 16 rows |
| --- | ---: | ---: | ---: | ---: |
| The module before | 2.40 | 2.72 | 2.82 | 3.00 |
| `late`, BF16 rows read directly, tiles of 8 | **2.15** | **2.15** | **2.19 to 2.21** | |
| `late-held` with `blocks` | | | | **2.37** |

It misses the target by 0.06 ms. The arm at 3 and 4 rows is `8-2-spread-bf16-direct-short`. In the order of a pass, and beside other kernels, the same product takes 2.21 ms at four rows.

`late` wins for this family only. With every matrix of a pass on its best late kernel, the pass takes 10.03, 10.11, 9.98 and 10.86 ms at 3, 4, 8 and 16 rows, against 11.12, 11.65, 11.98 and 13.16 before. But it loses for Q6_K 256 to 8,192, for Q8_0 8,192 to 260, for the head at 3 and 4 rows, for Q8_0 2,048 to 64 at 3, 4 and 16, and for Q8_0 8,192 to 256 at 16.

### Decoding without a conversion

Splash turns a code into the mantissa of an FP16 value, so nothing converts an integer to a float (`gguf_staged.h:18-31`). `mantissa` and `subnormal` do the same here. `mantissa` works in registers too and gives the same values there.

Every dense product in a chain, the fastest arm of each family:

| Rows | f32 rows, before | f32 rows | Either kind of row |
| ---: | ---: | ---: | ---: |
| 2 | 9.70 | 9.24 | |
| 4 | 11.68 | 10.95 | 9.94 |
| 8 | 12.04 | 11.69 | 9.97 |
| 16 | 13.58 | 12.53 | 10.62 |

The winners are the tables of `Choice::new` and `Choice::over_bf16`. So the two kinds of rows take different kernels and no longer give the same bits. Each stays within the limits.

### Passes of three rows

For [issue #139](https://github.com/ddonofrio/lwie/issues/139). A pass of three rows runs the kernels of four. `between` times kernels compiled for three, over f32 rows and before the new decoding (fe0fbac), in a chain:

| Rows | 2 | 3 | 4 | 8 | 9 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Projections | 7.731 | 8.794 | 9.317 | 9.449 | 9.996 | 10.377 |
| Every dense product | 9.859 | 11.141 | 11.750 | 11.903 | 12.717 | 13.125 |

With the fastest kernel for three rows in each family the projections take 8.607 ms and every product 10.735. The head gives 0.15 of that, with `lanes-4-8-spread-ahead` (1.674 against 1.823). BF16 rows now give more at three rows than those kernels did.

### A change of kernel costs time

A chain is slower when a product follows one of another kernel. The projections, by shape and in the order of a pass (0bf54ae):

| Rows | f32, by shape | f32, as in a pass | BF16, by shape | BF16, as in a pass |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6.134 | 6.406 | 6.179 | 6.444 |
| 2 | 6.563 | 7.191 | 6.713 | 7.463 |
| 4 | 7.839 | 8.624 | 7.077 | 7.655 |
| 8 | 8.044 | 8.823 | 7.155 | 7.767 |

Two kernels that do the same work, in turn over the in-projections, cost 0.16 ms more than one of them in the matrix units, 5 µs for each change, and nothing in registers. A kernel for each format lowers the cost of the order and loses more in the products.
**Copies of one kernel cost time too.** They have the same code, each in a pipeline of its own, and take turns over one family (87f2a40c, 8 rounds, GPU ms):

| Family, rows | 1 copy | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Q5_K 2,048 to 12,288, 1 | 1.977 | 1.977 | 2.033 | 2.056 |
| Q5_K 2,048 to 12,288, 4 | 2.668 | 2.672 | 2.839 | 2.859 |
| Q5_K 2,048 to 12,288, 8 | 2.717 | 2.725 | 2.898 | 2.942 |
| Q8_0 2,048 to 512, 1 | 0.611 | 0.611 | 0.623 | 0.681 |
| Q8_0 2,048 to 512, 4 | 0.848 | 0.850 | 0.900 | 0.936 |
| Q8_0 2,048 to 512, 8 | 0.861 | 0.864 | 0.911 | 0.945 |

So neither other code, nor another size of group, nor the change itself is what costs. Two copies are free, and four are not. That is how a cache of limited size behaves, and the likely one is that of the instructions. Eight copies add 6 µs to a dispatch of the first family at four rows and 0.9 µs to one of the second. A pass runs about ten kernels in each block, so there every kernel finds its code gone. A timing that repeats one kernel cannot see that, and it flatters kernels with much code. `cold` ranks them again, with other code before every product.

**The bytes of code set the limit, not the number of kernels.** `examples/kernel_change` generates kernels of straight code (06cea51b, 8 rounds, 96 dispatches of 16 groups in a chain, GPU µs a dispatch above one kernel in turn with itself):

| Statements | File of the code | Alone | 2 in turn | 3 | 4 | 6 | 8 | 16 | 24 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 14.3 KB | 1.10 | 0.00 | 0.01 | 0.01 | 0.02 | 0.02 | 0.04 | 0.05 |
| 64 | 20.5 KB | 1.83 | 0.01 | 0.03 | 0.11 | 0.39 | 0.43 | 0.49 | 0.53 |
| 256 | 42.6 KB | 3.39 | 1.49 | 1.57 | 1.61 | 1.65 | 1.71 | 1.95 | 2.19 |
| 1,024 | 136.9 KB | 15.63 | 0.19 | 0.26 | 0.39 | 0.62 | 0.87 | 1.82 | 2.81 |
| 2,048 | 261.9 KB | 29.94 | 0.30 | 0.56 | 0.79 | 1.30 | 1.80 | 3.78 | 5.77 |
| 4,096 | 515.6 KB | 58.51 | 0.52 | 0.97 | 1.54 | 2.51 | 3.53 | 7.71 | 38.90 |

- Kernels of 64 statements start to pay between 4 and 6 in turn, and those of 256 at 2. That is 256 to 384 statements in both cases.
- A kernel above that size pays also when it repeats itself: a statement takes 9 ns in the kernel of 256 alone, 15 in eight of them, and 14 in the kernel of 1,024 alone.
- Kernels with other constants in their code cost the same as copies. With 512 groups the extra is smaller, 1.18 µs for 24 kernels of 256, and with one group it is as with 16.
- 24 kernels of 4,096 statements jump again, so there is probably a second and larger cache behind the first. With 512 groups they are 3 to 5% faster than one, and nothing explains that.
- The file holds more than machine code, so these sizes compare kernels and do not give the size of the cache.

### What is left to Splash

About 0.87 ms at four rows, in a chain. The parts that are known:

- Q8_0 8,192 to 260: 0.24 ms. Splash splits the inputs of a matrix with few outputs over up to eight threadgroups (`matrixSplits`, `KernelSelection.cpp:131`). LWIE splits them only over the lanes of one group.
- Q5_K 2,048 to 12,288: 0.20 ms.
- The head in a chain, 0.08 ms, comes on top.
- The change of kernels. At four rows the projection families in the table above add up to 7.08 ms for LWIE and 6.65 for Splash. In the order of a pass they take 7.66 and 6.79, so the order costs LWIE 0.58 ms and Splash 0.14.

## The kernels before the products

The mixes, the recurrent step and the attention can store their rows in BF16, and the expert step needs no change: no dense product reads its row, and its router already rounds a copy for the experts. A form that writes both f32 and BF16 would serve only the five blocks whose mixed row the draft reads, so it is not built.

Each kernel stores the rounded value of what it stores in f32. One and the same product in the matrix units gives the same bits over both, which `dense-bf16` checked on the real model: 2,283 products at fe0fbac, and 1,720 at 87f2a40c, none with other bits.

## The family that rises most

[Issue #130](https://github.com/ddonofrio/lwie/issues/130) puts half of the rise with the rows of a pass in one family, the recurrent in-projection (Q5_K, 2,048 to 12,288). From 8 rows it runs in the matrix units, where [QWEN4-31](qwen4-31.md) found almost the same time at every number of rows. So the decoding of the codes should bind, and the arms that decode less are faster.

Splash's kernel for the same products differed from LWIE's in two ways that could matter, read in its source:

- It subtracts the zero point with the minimum in one fused operation (`gguf_staged.h:17`). LWIE takes 16 off each code first.
- The units read its rows from memory in BF16 (`gguf_matrix_tile.h:57`), as LWIE's `direct` arms do. Its authors measured 10% to 39% more time with the rows loaded into registers and other changes together, on an M6 (`gguf_matrix_tile.h:36`).

The mode `decode` times these arms, each over the rows of f32, of BF16 and of BF16 read directly:

| Arm | What changes | Bits |
| --- | --- | --- |
| `offset` | The minimum takes the zero point too, so four subtractions for each four weights go away | Last bit of a weight |
| `unpacked` | The same, and one operation unpacks and converts four codes | Last bit of a weight |
| `half` | The weights are computed in FP16. The scale rounds once more, except in Q8_0 | Q8_0 keeps them |
| `blocks` | A part takes 256 inputs at a time, so that the places of the scales in a header are known when the kernel compiles | Another order of the sums |
| `short` | Tiles of 8 rows in place of 16, for passes of up to 8 | The same |
| `late` | The units multiply the codes as int8, and the scales go to the sums | Other bits: the weights no longer round to FP16 |
| `late-held` | The same with the codes in registers, so nothing is copied | The same |
| `decode-only`, `undecoded` | Only the decoding, or only the product. They tell which part binds | No product |

In the emulation all of them stay within the limits of the matrix units, and `half` for Q8_0 and `short` keep every bit.

`late` is the one that takes the work away and not only makes it cheaper. A scale and a minimum serve 32 inputs of a column, or 16 in Q6_K. So a lane applies them to at most 16 sums and not to 32 weights, and nothing converts the codes to floats. They read their values of a product where Splash found them on this chip, because asking the library for each place cost Splash up to 25% more time (`gguf_prefill_int8_tile.h:73-75`). The lanes only put the bits of a Q5_K or Q6_K code together in a byte, 16 codes at a time. The codes of Q8_0 are the operand as they lie in memory. The attention multiplies rows in BF16 by int8 the same way, which ran on the device. Splash decodes these three formats to FP16 when it generates (`gguf_matrix_tile.h:23-31`). It multiplies int8 codes of Q8_0 only when it reads a prompt, with rows in int8 too (`gguf_prefill_int8_tile.h:2-6`). In the emulation the products of `late` stay within the limits, and rows of f32, of BF16 and of BF16 read directly give the same bits.

**Target**, from issue #120: the 30 in-projections within 0.3 ms of their read at 3 and 4 rows. They take 2.6 to 2.8 ms against 1.75 in [QWEN4-31](qwen4-31.md).

The arms run for every family of coded weights, and then for all the matrices of a pass at once, so that a way that wins for one matrix and loses for others shows it. The second half of a mix takes the decoding too, and `block_chain` in the mode `mixes` times it there. The first half multiplies each weight by the norm, so it stays as it is.

One idea is not built: another order of the header of Q5_K in the arranged matrix, with the four fields of a run side by side. It needs a run first that shows how much of the time the headers take.

## History

- 2026-12-24 · Opened with the program. It type-checks, and no device has run it.
- 2026-12-24 · Added the kernels that write BF16 and the option of the engine, off by default. They ran in the emulation only.
- 2026-12-24 · Added the arms that decode in other ways, after issue #130. They ran in the emulation only.
- 2026-12-24 · Added the arms `late` and `late-held`, which decode nothing. They ran in the emulation only.
- 2026-12-25 · The turn on the Mac mini. BF16 rows win from four rows on in whole passes. Added the decoding without a conversion, new tables of choices, and BF16 rows as the engine's default from three rows on.

**The kernels ranked with other code before each product** (`dense_time cold`, 14adce03, 7.4 minutes, all 11 families). The winners then ran in the order of a pass without that other code. 12 rounds, GPU ms:

| Rows | Projections: f32 | BF16 as before | BF16, cold winners | Read | With the mixes' matrices: BF16 as before | Cold winners |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.420 | 6.433 | 6.423 | 5.862 | 8.421 | 8.382 |
| 2 | 7.253 | 7.448 | 7.351 | 5.873 | 9.464 | 9.402 |
| 4 | 8.677 | 7.614 | 7.581 | 5.876 | 9.785 | 9.707 |
| 8 | 8.850 | 7.672 | 7.618 | 5.870 | 9.970 | 9.875 |
| 16 | 10.031 | 8.256 | 8.243 | 5.866 | 10.576 | 10.583 |

- At 4 and 8 rows the winners take 0.03 to 0.05 ms off the projections and 0.08 to 0.10 with the mixes' matrices. They are the choices of `over_bf16` for these sizes now. The arms were paired with the f32 kernels only, so this is a difference of medians. At 16 rows nothing is gained, and at 1 and 2 rows f32 stays, whose winners gain nothing either (0.00 and +0.04 ms).
- **Cold screens overstate.** Q6_K 256 to 8,192 at four rows takes 3.45 ms with `Subnormal` in 4 by 4 and 3.23 with `LateHeld` in 4 by 1. When eight copies take turns the two are 0.03 ms apart, and with the code loaded the winner is slower, 0.81 against 0.73. The other code takes more from a kernel than a pass does.
- **Loading the next kernel early does not pay.** `warmed` ran the next kernel on a few numbers beside the product before it. Against eight copies alone, at four rows over BF16, it saves up to 0.08 ms for some families and costs up to 0.14 for others.
- **What the code costs in a pass, by the copies:** eight copies add 0.29 ms to all projections at four rows over BF16. The products stand 1.7 ms above their read there, so most of that has another cause.

### Short code with small groups

`Choice::slim` splits the work as Splash does: few outputs in a group and the inputs in as many parts as it has SIMD groups. A part takes every so many-th 32 inputs, in short code whose addresses are computed once for each step. It decodes as `Subnormal` or `Mantissa`, and the units read the stored rows from memory. `dense_time slim` timed it in a chain, without the matrices of the mixes, in the order of a pass (91f0ef66, 12 rounds, GPU ms):

| Rows | Module before | Splash | Slim | Read |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 5.389 | 5.052 | **4.826** | 4.561 |
| 8 | 5.486 | 5.104 | **4.888** | 4.566 |
| 16 | 5.790 | 5.259 | **5.039** | 4.554 |

- It beats the module's kernel in all eight families at 4, 8 and 16 rows, in the medians. Splash's stays level or ahead only for Q8_0 2,048 to 8,192, by 0.007 ms at 16 rows.
- The in-projection takes 1.90, 1.93 and 1.98 ms, against 2.15, 2.21 and 2.38 before, and 1.95, 1.98 and 2.04 with Splash's kernel. That meets the target of the issue, 2.09.
- The order of a pass costs it 0.07 ms at four rows more than one family after another. The kernels before lost 0.19 and Splash's 0.02.
- The files of the code are smaller, 38 to 41 KB against 40 to 51. Splash's have 42 to 46.
- **At two rows it wins as well.** A second run (1171eeb0) has 4.748 ms with slim kernels in the order of a pass, 5.467 with the module's registers over f32 rows and 5.001 with Splash's kernels, in every round. Only the head (+0.02 ms) and Q8_0 2,048 to 64 (+0.017) lose, and keep their registers. So the rows of the blocks go to BF16 from two rows on. **Whole passes confirm it** (78ba216a, trees, four rounds that all agree): 14.724 ms with f32 rows and 14.441 with the engine's default at 2 rows, 17.270 and 16.191 at 3. That is 0.28 and 1.07 ms, so at two rows the pass keeps less than half of what the products gain alone. The cause is not known. BF16 for the head too gives 14.463 at 2 rows, which is level.
- At one row there is no gain: -0.07 ms in the order of a pass, with rounds that differ, and +0.03 and +0.05 in the two other orders.
- Which part of the change gives how much has not been separated: the short code, the split, or the decoding.

## Next step

1. The same form for the two halves of the mixes (issue 80's thread).
2. Libraries compiled for size, over a whole pass (issue 160).
