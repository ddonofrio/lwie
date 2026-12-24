# The fastest way to run a routed expert

[Back to the module](README.md) · Journal entries [QWEN4-18](../../../.agents/investigations/qwen4-18.md), [19](../../../.agents/investigations/qwen4-19.md), [20](../../../.agents/investigations/qwen4-20.md), [21](../../../.agents/investigations/qwen4-21.md) and [22](../../../.agents/investigations/qwen4-22.md) · [Issue #52](https://github.com/ddonofrio/lwie/issues/52)

The kernels match the scalar decoders on the M5 Pro. Their times are not measured yet. Every result here is about isolated kernels, not about an engine.

## The work

A block routes each row to 8 of 256 experts and adds a shared one. A routed expert is a gate and an up matrix of 2,048 inputs by 512 outputs in IQ4_XS, and a down matrix of 512 by 2,048 in Q4_K: 1,703,936 bytes. The pass computes `down · (SiLU(gate · x) * (up · x))`.

[Splash's profile](https://github.com/ddonofrio/lwie/pull/72) gives the figures to beat for 40 blocks: about 11.9 ms at 8 rows on 28 distinct experts, and 4.3 ms at one row on 8. Reading the bytes at the stated 307 GB/s takes 6.4 and 1.8 ms.

## Layouts

[The arrangement](compute/src/expert.rs) and [its test](compute/tests/expert.rs) run on any machine. All four hold the same bytes, so none changes how many experts fit in memory. The question of the issue about a layout that is faster and larger does not arise.

| Layout | Order | Conversion on a miss |
| --- | --- | --- |
| `file` | As the GGUF stores it | None: the SSD read can end in the expert's slot |
| `planes` | All codes of a matrix, then all its headers | Yes |
| `columns` | 32 rows side by side, then the headers in the same order | Yes |
| `nibbles` | Gate and up as in the file. In down, 32 rows side by side with the 32 codes of a group in 16 consecutive bytes, then the headers | Of down, 35% of the bytes |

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

With the `nibbles` layout, every method reads down in another way: the matrix units load its 4-bit codes from memory and convert them, and the lanes only scale each sum of 32 products. The M5 accepts this for plain 4-bit integers, so it fits Q4_K and not the uneven values of IQ4_XS. The method in the name then applies to gate and up.

Against Splash, all of them compute gate and up in the same SIMD group, which reads the input once for both and needs no barrier between them. `rows` and `walk` apply each scale once for 32 products.

## Correctness

[The fixture](compute/examples/expert_fixture.rs) takes 16 experts of the real file, one of each of 16 blocks, and a shared one. It computes eight rows with the scalar decoders of issue #47 and sums in f64. The device check compares every output of every kernel, for tiles of 1 to 8 rows, in three groupings of dispatches. The error is the root mean square of the difference over that of the result, for each route.

| Kernels | Limit | Reason |
| --- | ---: | --- |
| Hidden rows in FP32 | 1e-5 | Only the order of the sums differs |
| Hidden rows in BF16, exact codes | 1e-3 | A sum near a tie can round to the other BF16 value |
| Hidden rows in BF16, weights scaled in FP16 | 5e-3 | Each weight is rounded once more, which moves more ties |

Before the device, the kernel source ran in an emulation of the 32 lanes on the CPU, over random blocks. The largest errors were 3.6e-7, 1.3e-4 and 2.2e-3 in the order of the table. The emulation takes the operand places of the matrix units from Splash's documentation, which the device then confirmed.

**On the device**, on 2026-12-24 with macOS 27.2.1, all 28 kernels passed over real experts. The largest errors were 7.6e-7, 1.0e-4 and 3.3e-3. Against hidden rows that are not rounded, BF16 costs 2.2e-3 with exact codes and 2.3e-3 with scaled weights, so the rounding of the hidden rows dominates and the one of the weights adds little. `matrix-int8`, the shared scales of `matrix-late` and the `nibbles` layout were added afterwards. They pass in the emulation and wait for the device.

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
- **Outside control.** Splash's `gguf-moe-benchmark` at `4250b866`, in the same three formats. It draws its own routes and its layer adds the router, the grouping and the shared expert, so it is a reference point and not a paired comparison.

Rules fixed before the run:

- Every arm runs in every round, in mirrored orders. A visit is one unmeasured command and the median of three.
- The first kernel runs twice in a round. The spread of that difference is the noise.
- A difference counts if its median exceeds five times the noise's median and all rounds agree in its sign.
- A layout that needs conversion wins only if its gain exceeds the cost of converting the experts that miss, 14 to 26 in a cycle of code.
- A method that wins at some row counts is used at those.

## Commands

Use an idle Mac with Splash's server and `lwied` stopped. From [the compute library](compute/README.md):

```sh
OUT="$HOME/lwie-expert-pass"
MODEL=/Users/diego/code/splash/models/gguf/MODEL-00001-of-00002.gguf
mkdir -p "$OUT"
cargo run --release --locked --example expert_fixture -- "$OUT/fixture" "$MODEL"
swiftc -O tests/expert_pass_metal.swift -o "$OUT/expert_pass"
"$OUT/expert_pass" probe src/expert_pass.metal "$OUT/fixture" | tee "$OUT/probe.txt"
"$OUT/expert_pass" check src/expert_pass.metal "$OUT/fixture" | tee "$OUT/check.txt"
"$OUT/expert_pass" time src/expert_pass.metal "$OUT/fixture" --rounds 12 | tee "$OUT/time.txt"
"$OUT/expert_pass" time src/expert_pass.metal "$OUT/fixture" --rounds 12 --slots 6000 \
  --only file-rows,file-walk,file-matrix,file-mixed --cases same-1,step-8 | tee "$OUT/time-large.txt"
```

The four stores of 1,536 experts take 10.5 GB. The last line uses one store of 6,000 experts, 10.2 GB, close to the size that the engine will hold, and shows whether the size alone costs time.

`probe` asks the compiler which operand types the matrix product takes. A 4-bit operand would read Q4_K codes without a decoder.
