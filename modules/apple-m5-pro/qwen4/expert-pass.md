# The fastest way to run a routed expert

[Back to the module](README.md) · Journal entries [QWEN4-18](../../../.agents/investigations/qwen4-18.md), [19](../../../.agents/investigations/qwen4-19.md), [20](../../../.agents/investigations/qwen4-20.md), [21](../../../.agents/investigations/qwen4-21.md), [22](../../../.agents/investigations/qwen4-22.md), [23](../../../.agents/investigations/qwen4-23.md) and [24](../../../.agents/investigations/qwen4-24.md) · [Issue #52](https://github.com/ddonofrio/lwie/issues/52)

Store each expert in the `tiles` layout and pick the kernel by the rows of the step: `tiles-walk-split4` from two rows, and its form `from2` with the shared expert first in a step of one row. `tiles-walk-split4` is the fastest pass measured at 4 and 8 rows and level with the fastest at 2. The kernels match the scalar decoders within the limits below, and the layout takes the bytes of the file. Every result here is about isolated kernels, not about an engine.

GPU time of 40 blocks, without the shared expert, on 2026-12-24:

| Step | Experts in a block | Only reading the bytes | File's order, best kernel | `tiles-walk-split4` |
| --- | ---: | ---: | ---: | ---: |
| 2 rows | 13 | 3.13 ms | 3.66 ms | **3.51 ms** |
| 4 rows | 19 | 4.51 ms | 5.72 ms | **5.25 ms** |
| 8 rows | 28 | 6.69 ms | 8.52 ms | **7.69 ms** |
| 1 row | 8 | 1.99 ms | **2.24 ms** | 2.29 ms |

Splash's normal cycles check 3.5 to 4.6 rows on average, so the row of 4 matters most. Steps of 3, 5 and 6 rows are not measured.

**This does not show that LWIE's pass beats Splash's.** Splash's own benchmark gives its passes a little less time for each byte, [as compared below](#against-splash). So the opening that its profile found is mostly not in the kernel but [around it](#where-the-opening-is), and the next measurement is this pass beside SSD reads and conversions.

## The work

A block routes each row to 8 of 256 experts and adds a shared one. A routed expert is a gate and an up matrix of 2,048 inputs by 512 outputs in IQ4_XS, and a down matrix of 512 by 2,048 in Q4_K: 1,703,936 bytes. The pass computes `down · (SiLU(gate · x) * (up · x))`.

[Splash's profile](https://github.com/ddonofrio/lwie/pull/72) gives the figures to beat for 40 blocks: about 11.9 ms at 8 rows on 28 distinct experts, and 4.3 ms at one row on 8. Reading the bytes at the stated 307 GB/s takes 6.4 and 1.8 ms.

## Layouts

[The arrangement](compute/src/expert.rs) and [its test](compute/tests/expert.rs) run on any machine. All five hold the same bytes, so none changes how many experts fit in memory. The question of the issue about a layout that is faster and larger does not arise.

| Layout | Order | Conversion on a miss |
| --- | --- | --- |
| `file` | As the GGUF stores it | None: the SSD read can end in the expert's slot |
| `planes` | All codes of a matrix, then all its headers | Yes |
| `columns` | 32 rows side by side, then the headers in the same order | Yes |
| `nibbles` | Gate and up as in the file. In down, each 32 rows keep the 32 codes of a group in 16 consecutive bytes, side by side, and then their headers | Of down, 35% of the bytes, inside the slot |
| `tiles` | `columns` for gate and up, `nibbles` for down | Yes, from a staging buffer |

In both formats, 64 consecutive inputs of a row lie in 32 consecutive bytes of codes. That is why the file's order needs no preparation.

## Methods

[The kernels](compute/src/expert_pass.metal) run over each layout.

| Method | Idea |
| --- | --- |
| `rows` | A SIMD group computes one output at a time. Each lane keeps its own 64 inputs in registers and goes through the outputs, so the inputs are read once and not once for each output |
| `walk` | A lane computes one output over all inputs, as Splash does at one and two rows |
| `matrix` | The M5's matrix units multiply 16 rows by 32 columns. A lane decodes and scales the weights first, as Splash does from three rows |
| `matrix-late` | The same, with the scale applied to each sum of 32 products. The codes stay exact, and each lane decodes the scales of one column for all |
| `matrix-int8` | `matrix-late` with the codes as int8, which the matrix units also accept against BF16 rows |
| `mixed` | `rows` for tiles of one and two rows, `matrix` from three. `mixed-late` uses `matrix-late` |

With `nibbles` and `tiles`, every method reads down in another way: the matrix units load its 4-bit codes from memory and convert them, and the lanes only scale each sum of 32 products. The M5 accepts this for plain 4-bit integers, so it fits Q4_K and not the uneven values of IQ4_XS. The method in the name then applies to gate and up.

`rows` and `walk` apply each scale once for 32 products, where Splash scales every weight. The names add these choices:

| Suffix | Choice |
| --- | --- |
| `split2`, `split4`, `split8` | That many SIMD groups share 32 outputs of gate and up. For `matrix` and `walk`, one half of them computes gate and the other up, and from four each takes a part of the inputs. `rows` divides the outputs. All are `mixed`, with the table of code pairs in threadgroup memory |
| `walk-split4` | The same, with `walk` in place of `rows` for one and two rows |
| `from2`, `from3` | Tiles below that many rows compute down with `rows` and not with the matrix units |
| `chained` | Both products in one dispatch. Down waits for the hidden rows of its own expert only |
| `direct` | The matrix units read the int8 codes of the shared expert from the file's blocks |
| `shared` | With the shared expert. With pieces, `nibbles` and `tiles` then compute down as `from3` does |

## Correctness

[The fixture](compute/examples/expert_fixture.rs) takes 16 experts of the real file, one of each of 16 blocks, and a shared one. It computes eight rows with the scalar decoders of issue #47 and sums in f64. The device check compares every output of every kernel, for tiles of 1 to 8 rows, in three groupings of dispatches. The error is the root mean square of the difference over that of the result, for each route.

| Kernels | Limit | Reason |
| --- | ---: | --- |
| Hidden rows in FP32 | 1e-5 | Only the order of the sums differs |
| Hidden rows in BF16, exact codes | 1e-3 | A sum near a tie can round to the other BF16 value |
| Hidden rows in BF16, weights scaled in FP16 | 5e-3 | Each weight is rounded once more, which moves more ties |

Before the device, the kernel source ran in an emulation of the 32 lanes on the CPU, over random blocks. The largest errors were 3.6e-7, 1.3e-4 and 2.2e-3 in the order of the table. The emulation takes the operand places of the matrix units from Splash's documentation, which the device then confirmed.

**On the device**, on 2026-12-24 with macOS 27.2.1, every kernel in the tables below passed over real experts, in five checks as the kernels grew. The largest errors were 7.6e-7, 1.0e-4 and 3.3e-3. Against hidden rows that are not rounded, BF16 costs 2.2e-3 with exact codes and 2.3e-3 with scaled weights, so the rounding of the hidden rows dominates and the one of the weights adds little. Two forms failed there. `matmul2d` refuses products of fewer than 8 rows, and a product of 8 rows by 16 columns with int8 codes from memory compiled but gave wrong sums. The second was most likely our own error, found later by reading: the call swapped the number of outputs and of inputs, which differ only with 16 columns. The corrected product is `tiles-walk-split2-direct` and has not run on the device.

The matrix units take FP16, int8 and uint8 weights from registers. They take 4-bit weights only from memory, where 17 cases of small integers gave exact sums.

## Measurement

One command runs 40 blocks. No expert repeats inside a command and each round reads others, so the weights come from memory. A block waits for the one before, as in the model.

| Case | Rows | Routed experts in a block |
| --- | ---: | ---: |
| `same-1`, `same-2`, `same-4`, `same-8` | 1, 2, 4, 8 | 8, which all rows share |
| `step-2`, `step-4`, `step-8` | 2, 4, 8 | 13, 19 and 28, as Splash's steps touched |
| `step-1-shared`, `step-8-shared` | 1, 8 | 8 and 28, and the shared expert |

`same-1` is also the plain step of one row. In the other steps a synthetic popularity spreads the rows, so about half of the experts have one row.

- **Bound.** `read only` reads the same experts and computes nothing.
- **Dispatches.** `each` uses one dispatch for each expert. `free` removes the waits between blocks and shows what they cost. It is a diagnostic, because the model cannot run so.
- **Outside reference.** Splash's `gguf-moe-benchmark` at `4250b866`, in the same three formats. It draws its own routes and its layer adds the router, the grouping and the shared expert, so it is a reference point and not a paired comparison.

Rules fixed before the run:

- Every arm runs in every round, in mirrored orders. A visit is one unmeasured command and the median of three.
- The first kernel runs twice in a round. The spread of that difference is the noise.
- A difference counts if its median exceeds five times the noise's median and all rounds agree in its sign.
- A layout that needs conversion wins only if its gain exceeds the cost of converting the experts that miss, 14 to 26 in a cycle of code.
- A method that wins at some row counts is used at those.

The third rule applies to a kernel against the first of its run. Between two other kernels the tables compare medians of the same run, and the text says "faster" only where the ranges of the 12 rounds do not overlap or a second run repeats the order.

## Results

Milliseconds of GPU time for 40 blocks, medians of 12 rounds. The first four columns come from the run of 14:45 UTC. The columns with the shared expert come from the runs of 14:50 and 15:00.

| Kernel | 2 rows | 4 rows | 8 rows | 1 row | 1 row and shared | 8 rows and shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Only reading the routed bytes | 3.11 | 4.49 | 6.65 | 2.02 | 2.01 | 6.84 |
| `file-rows` | 4.04 | 8.17 | 15.52 | 2.76 | 3.37 | 22.27 |
| `file-mixed` | 4.06 | 6.62 | 9.60 | 2.76 | 3.41 | 10.86 |
| `file-split4` | 3.67 | 5.76 | 8.50 | 2.23 | 2.56 | 9.21 |
| `file-split8` | 3.76 | 5.97 | 8.88 | 2.22 | 2.65 | 9.50 |
| `file-walk-split4` | 3.89 | 5.86 | 8.73 | 2.45 | 2.72 | 9.48 |
| `columns-split4` | 3.85 | 5.90 | 8.65 | 2.31 | 2.66 | 9.32 |
| `columns-walk-split4` | 3.74 | 5.55 | 8.21 | 2.26 | 2.52 | 8.90 |
| `nibbles-split4` | **3.52** | 5.48 | 8.00 | 2.29 | 2.56 | 8.96 |
| `tiles-split4` | 3.63 | 5.62 | 8.25 | 2.38 | 2.66 | 9.16 |
| `tiles-walk-split4` | **3.52** | **5.32** | **7.78** | 2.29 | 2.54 | **8.72** |
| `tiles-walk-split4-from2` | 3.70 | 5.43 | 7.90 | 2.23 | | |
| `columns-walk-split2` | 3.75 | 5.87 | 8.66 | **2.19** | | |

Two more processes gave `tiles-walk-split4` 5.28 and 5.25 ms at 4 rows and 7.71 and 7.69 at 8, with the same order of the best kernels.

With the shared expert, `nibbles` and `tiles` were built as `from3`. Without it, `from3` takes 8.01 ms at 8 rows where the plain form takes 7.78, so their last column is not their best form.

**Conversion on a miss.** A GPU command that rewrites 14, 20 or 26 experts takes 0.06, 0.09 and 0.11 ms for `nibbles` and 0.18, 0.26 and 0.34 ms for `tiles`. Its bytes match the scalar arrangement. Against the file's order at 8 rows, `tiles` gains 0.73 ms and pays at most 0.34. Against `nibbles` it gains 0.22 to 0.26 ms and pays 0.12 to 0.23 more, so the two are close when a step misses often. `nibbles` also converts inside the slot, so the SSD read needs no other buffer. These conversions ran alone, not beside SSD reads.

**How many experts fit.** The same number, since no layout changes the size. Codes widened to int8 for gate and up would take 2.8 MB an expert. Reading 28 of those alone would take about 11 ms, more than the whole pass takes now, so that layout was not built. A store of 6,000 slots, 10.2 GB, costs no measurable time over one of 1,536: 7.73 against 7.69 ms at 8 rows.

**What gave the time**

| Choice | At 8 rows | At 1 row |
| --- | --- | --- |
| Matrix units from 3 rows | 15.5 to 9.6 ms | not used |
| Gate and up split among four SIMD groups | 9.5 to 8.5 ms | 2.44 to 2.23 ms |
| 4-bit codes of down read by the matrix units | 8.5 to 8.0 ms | 2.23 to 2.29 ms, slower |
| Interleaved gate and up, with `walk` below 3 rows | 8.0 to 7.8 ms | 2.29 ms, equal |
| Table of code pairs in threadgroup memory | 9.6 to 9.5 ms | 2.76 to 2.44 ms |

**What did not**

- `matrix-late` and `matrix-int8` lose 5% to 40% to `matrix`, except on `columns` at one and two rows where neither is of use. The exact codes cost more shader work than they save.
- Eight pieces are slower than four from 2 rows on.
- One dispatch for each expert costs up to 6% at 4 and 8 rows and about nothing at one and two.
- The experts with most rows first helped the unsplit kernels by 2% to 7%. With four pieces it costs 2% to 8% at 4 and 8 rows. The shared expert first saves 3% in a step of one row.
- `chained` is slower than two dispatches on `tiles`, by 7% to 13%. On `columns` the two are level.
- `direct` is slower than the split kernels for the shared expert.
- `planes` beat the file's order by 7% at 4 rows and lost 11% at one row, both without pieces. `tiles` already keeps headers apart from codes, so `planes` was not run with pieces.

The waits between dependent dispatches still take about 0.8 ms of the 7.7 at 8 rows, and 0.4 of the 2.3 at one.

## Against Splash

| Work with the shared expert | Splash's passes | `tiles-walk-split4` |
| --- | ---: | ---: |
| 1 row, 8 routed experts, 40 blocks | 2.35 ms | 2.54 ms, or 2.46 with the shared expert first |
| 8 rows, bytes of weights for each second | 258 GB/s | 234 GB/s |

Splash's figures come from its `gguf-moe-benchmark` at `4250b866`, multiplied from one layer to 40. Its step of 8 rows has 23 routed experts in a block and ours 28, so only the rate compares. The rate counts the routed experts and the 3,342,336 bytes of the shared one. These are not the same measurement. It runs 16 layers over 256 experts, repeats one command 20 times, draws other routes and has one dependent dispatch in a layer where ours has two. A store of 320 slots instead of 1,536 took 2% to 3% off our time, which does not close the gap.

**What would settle it.** Splash's expert kernel and `tiles-walk-split4` in one program, over the same routes and the same experts, in mirrored orders at 1 to 6 and 8 rows.

**One kernel for each number of rows.** The layout is fixed once an expert is stored, but the kernel is not. In [the corrected baseline](https://github.com/ddonofrio/lwie/pull/74), 16% to 19% of Splash's sampled cycles verify a single row, so that step deserves its own kernel. Without the shared expert, `from2` takes 2.23 ms there instead of 2.29. With it, the 2.54 and 2.46 ms above already compute down that way, so 2.46 is the best one-row time measured with this layout and no further gain is implied.

## Where the opening is

[Splash's profile](https://github.com/ddonofrio/lwie/pull/72) puts 11.9 ms of an 8-row cycle in the expert passes, where reading their bytes takes 6.4. Its kernel alone reaches about 258 GB/s, near 8 ms for those bytes. So about 4 of the 5.5 ms come from what surrounds the kernel.

- **Not from the SSD.** The 11.9 ms are of a captured cycle with every expert resident and no host steps. The waits for reads come on top: 2.3 to 4.3 ms in the median cycle of the code prompts.
- **At most 0.5 ms from the repack**, by the same profile. In normal cycles the repack of experts just read is a separate cost, 2.9 ms with each dispatch alone. The 0.34 ms of `tiles` above are of one command over bytes at rest, so the two do not compare yet.
- **Probably from waits between dependent dispatches.** Splash chains both products only for a resident store. With experts that stream from the SSD it runs four expert dispatches in a block. The figure also holds every wait that the profile could not give to another kernel. This cause is an inference and was not measured.

For LWIE this means that few dependent dispatches in a block, cheap conversions and reads that delay nothing matter more than a faster kernel. The next measurement is the pass with misses: conversions in the same command, with and without SSD reads beside it.

## Next measurements

Not run yet. Both modes first check every output against the scalar decoders.

- **`beside`** · [QWEN4-25](../../../.agents/investigations/qwen4-25.md). A step with 14 or 26 missing experts, with no reads, reads of up to 2 GB/s and reads as fast as the SSD gives them. A missing expert is converted before its block, converted beside the resident experts, or run in the file's order and converted afterwards.
- **`compare`** · [QWEN4-26](../../../.agents/investigations/qwen4-26.md) and [QWEN4-27](../../../.agents/investigations/qwen4-27.md). Splash's kernels, from the library of its own build, against `tiles` at 1 to 6 and 8 rows, in mirrored orders over the same experts. Extra dispatches that do almost nothing show what each wait costs.

```sh
"$OUT/expert_pass" beside src/expert_pass.metal "$OUT/fixture" "$MODEL" | tee "$OUT/beside.txt"
"$OUT/expert_pass" compare src/expert_pass.metal "$OUT/fixture" SPLASH/build/splash.metallib | tee "$OUT/compare.txt"
```

## Commands

Use an idle Mac with Splash's server and `lwied` stopped. From [the compute library](compute/README.md):

```sh
OUT="$HOME/lwie-expert-pass"
MODEL=/Users/diego/code/splash/models/gguf/MODEL-00001-of-00002.gguf
KERNELS=file-rows,file-mixed,file-split4,columns-walk-split4,nibbles-split4,tiles-split4,tiles-walk-split4
mkdir -p "$OUT"
cargo run --release --locked --example expert_fixture -- "$OUT/fixture" "$MODEL"
swiftc -O tests/expert_pass_metal.swift -o "$OUT/expert_pass"
"$OUT/expert_pass" probe src/expert_pass.metal "$OUT/fixture" | tee "$OUT/probe.txt"
"$OUT/expert_pass" check src/expert_pass.metal "$OUT/fixture" | tee "$OUT/check.txt"
"$OUT/expert_pass" convert src/expert_pass.metal "$OUT/fixture" | tee "$OUT/convert.txt"
"$OUT/expert_pass" time src/expert_pass.metal "$OUT/fixture" --only "$KERNELS" | tee "$OUT/time.txt"
"$OUT/expert_pass" time src/expert_pass.metal "$OUT/fixture" --slots 6000 \
  --only tiles-walk-split4 --cases same-1,step-8 | tee "$OUT/time-large.txt"
```

Each layout named takes a store of 1,536 experts, 2.6 GB. The last line uses one store of 6,000, 10.2 GB, close to the size that the engine will hold. The raw logs of 2026-12-24 stay on the maintainer's Mac, in `.build/qwen4-expert-evidence`. Swap did not grow in any run.

`probe` asks the compiler which operand types the matrix product takes from registers.
