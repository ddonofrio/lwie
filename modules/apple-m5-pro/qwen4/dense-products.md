# The dense products of a pass

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Journal entry [QWEN4-31](../../../.agents/investigations/qwen4-31.md) · [Issue #79](https://github.com/ddonofrio/lwie/issues/79)

[The kernels](compute/src/dense_product.metal) multiply a stored matrix by the 1 to 16 rows of a pass. On the Mac mini they pass their check on the real model at every number of rows.

In passes of two rows or more they read [rows in BF16](#rows-in-bf16), and the head from three. That takes 0.3 ms off a whole pass at 2 rows, 1.1 at 3 and 4, 1.7 at 8 and 2.2 at 16.

At one row the products that Splash's profile counts as projections take **5.16 ms**, against 5.5 in Splash. The head adds **1.40 ms** to them, against 1.41. In a command of its own the head takes 1.60 ms, so the engine should not give it one.

## Use

[`DenseProducts`](compute/src/dense_product.rs) compiles the kernels for a set of shapes and picks one for the rows of each pass.

1. `prepare` rewrites the matrices in the [arranged order](compute/src/dense_product/arrange.rs), once after the load and before any command. It keeps the size of each matrix. It also marks their views, so a second call changes nothing and a product refuses a matrix in the wrong order. Other kernels have to ask: one that reads the order of the file, such as an expert pass over the shared expert, checks that `View::arranged` is not `Some(true)`.
2. `encode` multiplies rows of f32, or of BF16 in the kernels of `over_bf16`, and writes rows of f32. The outputs have the order of the tensor's rows.
3. `encode_add` adds each output into the four streams of its row, times the weight of each stream. The output matrices of a block end so.

Rows start at a multiple of 16 bytes, and a view can hold more than the product reads: the stride of a row is free. Neither call adds a barrier.

## The matrices

| Product | Format | Inputs to outputs | In a pass |
| --- | --- | --- | ---: |
| Stream mix, down with the inject rows | Q8_0 | 8,192 to 260 | 80 |
| Stream mix, up | Q6_K | 256 to 8,192 | 80 |
| Recurrent queries, keys, values and gate | Q5_K | 2,048 to 12,288 | 30 |
| Recurrent beta and alpha | Q8_0 | 2,048 to 64 | 30 |
| Recurrent and attention output | Q8_0 | 4,096 to 2,048 | 40 |
| Attention queries with their gates | Q8_0 | 2,048 to 8,192 | 10 |
| Attention keys and values, shared expert gate and up | Q8_0 | 2,048 to 512 | 100 |
| Shared expert down | Q8_0 | 512 to 2,048 | 40 |
| Index queries, index keys | BF16 | 2,048 to 512 and 128 | 10 each |
| Router | F32 | 2,048 to 256 | 40 |
| Output mix, down and up | Q8_0 | 8,192 to 256, 256 to 8,192 | 1 each |
| Head | Q6_K | 2,048 to 248,320 | 1 |

## Times

These are the kernels over rows of f32 before the decoding of [QWEN4-51](../../../.agents/investigations/qwen4-51.md#results). The next section has the present ones. M5 Pro, GPU time, medians of 12 rounds. Each family is every matrix of that shape in a pass, and each cell gives milliseconds and GB/s. In `free` the products run at once. In `chain` each waits for the one before. *Read* is the rate, at one row, of a kernel that only reads the same bytes. The stated bandwidth is 307 GB/s.

| Family | Order | 1 row | 2 rows | 4 rows | 8 rows | 16 rows | Read |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 8,192 to 260 | free | 0.621 · 292 | 0.638 · 284 | 0.677 · 267 | 0.691 · 262 | 0.779 · 232 | 296 |
| Q8_0 8,192 to 260 | chain | 0.818 · 221 | 0.991 · 183 | 1.258 · 144 | 1.274 · 142 | 1.418 · 128 | 245 |
| Q6_K 256 to 8,192 | free | 0.477 · 289 | 0.488 · 282 | 0.583 · 236 | 0.609 · 226 | 0.685 · 201 | 299 |
| Q6_K 256 to 8,192 | chain | 0.641 · 215 | 0.670 · 205 | 0.812 · 169 | 0.826 · 167 | 0.912 · 151 | 237 |
| Q5_K 2,048 to 12,288 | free | 1.748 · 297 | 1.968 · 264 | 2.506 · 207 | 2.646 · 196 | 2.830 · 183 | 300 |
| Q5_K 2,048 to 12,288 | chain | 1.882 · 276 | 2.139 · 243 | 2.717 · 191 | 2.821 · 184 | 3.003 · 173 | 287 |
| Q8_0 2,048 to 64 | free | 0.018 · 230 | 0.021 · 198 | 0.030 · 137 | 0.026 · 161 | 0.027 · 154 | 246 |
| Q8_0 2,048 to 64 | chain | 0.085 · 49 | 0.109 · 38 | 0.129 · 32 | 0.172 · 24 | 0.183 · 23 | 41 |
| Q8_0 4,096 to 2,048 | free | 1.184 · 301 | 1.372 · 260 | 1.457 · 245 | 1.508 · 236 | 1.572 · 227 | 299 |
| Q8_0 4,096 to 2,048 | chain | 1.286 · 277 | 1.414 · 252 | 1.436 · 248 | 1.458 · 244 | 1.545 · 231 | 276 |
| Q8_0 2,048 to 8,192 | free | 0.592 · 301 | 0.603 · 296 | 0.618 · 288 | 0.646 · 276 | 0.685 · 260 | 301 |
| Q8_0 2,048 to 8,192 | chain | 0.615 · 290 | 0.647 · 276 | 0.705 · 253 | 0.749 · 238 | 0.797 · 224 | 289 |
| Q8_0 2,048 to 512 | free | 0.374 · 298 | 0.394 · 283 | 0.441 · 253 | 0.453 · 246 | 0.497 · 224 | 299 |
| Q8_0 2,048 to 512 | chain | 0.570 · 195 | 0.677 · 165 | 0.723 · 154 | 0.734 · 152 | 0.771 · 144 | 213 |
| Q8_0 512 to 2,048 | free | 0.151 · 295 | 0.162 · 274 | 0.164 · 272 | 0.168 · 266 | 0.179 · 249 | 295 |
| Q8_0 512 to 2,048 | chain | 0.226 · 197 | 0.266 · 167 | 0.283 · 157 | 0.287 · 155 | 0.304 · 147 | 214 |
| F32 2,048 to 256 | free | 0.286 · 293 | 0.286 · 294 | 0.289 · 290 | 0.292 · 287 | 0.298 · 281 | 298 |
| F32 2,048 to 256 | chain | 0.357 · 235 | 0.382 · 220 | 0.409 · 205 | 0.414 · 203 | 0.433 · 194 | 244 |
| BF16 2,048 to 512 | free | 0.073 · 286 | 0.076 · 276 | 0.082 · 257 | 0.084 · 251 | 0.085 · 247 | 286 |
| BF16 2,048 to 512 | chain | 0.089 · 235 | 0.102 · 207 | 0.104 · 201 | 0.106 · 198 | 0.110 · 191 | 245 |
| BF16 2,048 to 128 | free | 0.021 · 249 | 0.024 · 218 | 0.025 · 206 | 0.026 · 205 | 0.027 · 194 | 254 |
| BF16 2,048 to 128 | chain | 0.043 · 120 | 0.050 · 105 | 0.060 · 87 | 0.061 · 86 | 0.068 · 77 | 137 |
| Q8_0 8,192 to 256 | alone | 0.011 · 198 | 0.014 · 154 | 0.019 · 117 | 0.019 · 118 | 0.025 · 88 | 232 |
| Q8_0 256 to 8,192 | alone | 0.010 · 218 | 0.012 · 180 | 0.014 · 160 | 0.014 · 162 | 0.016 · 143 | 232 |
| Q6_K 2,048 to 248,320 | alone | 1.603 · 260 | 1.628 · 256 | 1.843 · 226 | 1.953 · 214 | 2.159 · 193 | 302 |

Sums over the pass, in milliseconds. The bound reads the same bytes once at 307 GB/s. Splash's figures are for one row, from [its profile](splash-profile.md#headroom).

| Products | Order | 1 row | 2 rows | 4 rows | 8 rows | 16 rows | Read | Bound | Splash |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Projections | free | 5.16 | 5.67 | 6.59 | 7.06 | 7.82 | 5.07 | 5.0 | 5.5 |
| Projections | chain | 6.53 | 7.69 | 9.23 | 9.46 | 10.41 | 5.87 | 5.0 | |
| Every dense product | free | 6.92 | 7.48 | 8.63 | 9.26 | 10.21 | 6.82 | 6.7 | |
| Every dense product | chain | 8.48 | 9.72 | 11.59 | 12.03 | 13.27 | 7.75 | 6.7 | |

Splash's 5.5 ms come from the dispatches of one kernel back to back in a command. The closest order here is `free`. A real pass lies between the two orders: some of its products wait for others and some do not.

### The head

| Set, one row | Product | Read | Loss |
| --- | ---: | ---: | ---: |
| The head alone | 1.604 | 1.385 | 0.219 |
| The head twice | 2.994 | 2.769 | 0.222 |
| The ten matrices of attention queries | 0.592 | 0.593 | none |
| The queries, then the head | 1.978 | 1.974 | 0.003 |
| The projections | 5.174 | 5.090 | 0.076 |
| The projections, then the head | 6.570 | 6.498 | 0.082 |

The loss column is the median of the differences round by round. A command with the head alone pays about 0.22 ms once, whatever share of the head it computes down to an eighth. After other products the head adds 1.39 to 1.42 ms at one and two rows, free or chained, which is about what reading it takes. The cause of the cost alone is unknown.

**At 4, 8 and 16 rows the place of the head decides its kernel.** Each kernel below ran in 24 rounds in each of two runs, and the cells give both medians. *After a read* is the added time behind a barrier after a read of 64 MB, from the head's own thread ([issue #86](https://github.com/ddonofrio/lwie/issues/86)), and the other columns are whole commands. A kernel is its SIMD groups, its parts and `s` for spread.

| Rows | Kernel | The head alone | After a read | Projections and head, free | Projections and head, chain |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | 4-4s, in use | 1.839, 1.840 | | 8.23, 8.27 | 10.87, 10.95 |
| 4 | 4-4 | 1.860, 1.868 | | 8.28, 8.28 | 10.90, 10.99 |
| 4 | 8-8s | 1.896, 1.900 | | 8.30, 8.33 | 10.93, 11.00 |
| 4 | 4-2s | 1.854, 1.855 | | 8.75, 8.76 | 11.38, 11.44 |
| 8 | 8-8s, in use | 1.952, 1.954 | 1.798, 1.793 | 8.83, 9.00 | 11.21, 11.22 |
| 8 | 4-4s | 1.885, 1.893 | 2.109, 2.139 | 8.75, 8.95 | 11.55, 11.52 |
| 8 | 4-4 | 1.921, 1.925 | 1.782, 1.767 | 8.81, 8.99 | 11.56, 11.56 |
| 8 | 4-2s | 1.896, 1.896 | 2.275, 2.276 | 9.25, 9.37 | 11.63, 11.69 |
| 16 | 8-8s, in use | 2.158, 2.193 | 2.022, 2.021 | 9.72, 10.01 | 12.40, 12.37 |
| 16 | 4-4s | 2.018, 2.039 | 2.328, 2.348 | 9.59, 9.91 | 12.33, 12.34 |
| 16 | 4-4 | 2.060, 2.093 | 1.914, 1.917 | 9.62, 9.97 | 12.69, 12.65 |
| 16 | 4-2s | 2.013, 2.036 | 2.371, 2.361 | 10.03, 10.19 | 12.70, 12.81 |

In a pass the head waits for the output mix, so the two columns with a wait count most. At 8 and 16 rows 8-8s is the only kernel that is fast in both. It costs up to 0.14 ms where the head runs alone, which the engine should not do. The other kernels fall into two groups of times about 0.35 ms apart from one visit to the next, whose cause is unknown.

With 4-2s, the first choice, every dense product took 9.63 and 10.50 ms at 8 and 16 rows at once, and 12.34 and 13.54 in a chain. The tables above have the times with 8-8s.

### Open

- **Rates below 85% of the best family's, at one row and free (256 of 301 GB/s):** Q8_0 2,048 to 64, BF16 2,048 to 128 and the two output mixes. They take 0.06 ms together, and even reading them alone stays below that rate. The head alone, at 260, is just above it.
- **Waits between products** add 1.4 ms to the projections at one row and 2.6 at 16, if every product waits. Fewer waits in the engine gain more than another kernel can.
- Q8_0 4,096 to 2,048 is 2% to 7% faster in the matrix units when it keeps the order of the file, from 2 to 16 rows, and 1% slower at one row. This has no timing in a chain.
- Q8_0 4,096 to 2,048 at two rows uses the kernel that is 3% faster in a chain and 10% slower at once with others.

The [screen](dense-products-screen.md) has the fastest arm of every kind, and the [journal](../../../.agents/investigations/qwen4-31.md) what each idea gave.

## Rows in BF16

The matrix units round their rows to BF16 anyway. So from two rows on, and for the head from three, the engine stores the rows between a kernel and the dense products after it in BF16, and the units read them from memory by themselves. `Form::rounded` gives, for each kind of row, the size of a pass from which on it applies. An engine with a stage in registers, or on another GPU, keeps f32.

GPU milliseconds of the projections, medians of 12 rounds of one run ([QWEN4-51](../../../.agents/investigations/qwen4-51.md) has each family):

| Rows | Order | f32 rows | BF16 rows | Splash's kernels | Read |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | free | **5.13** | 5.17 | 5.24 | 5.08 |
| 2 | free | **5.38** | 5.63 | 5.37 | 5.06 |
| 4 | free | 6.48 | **5.86** | 5.89 | 5.06 |
| 8 | free | 6.98 | **5.82** | 6.03 | 5.06 |
| 16 | free | 7.79 | **6.07** | 6.22 | 5.07 |
| 1 | chain | **6.39** | 6.38 | 6.45 | 5.85 |
| 2 | chain | **7.21** | 7.42 | 6.90 | 5.88 |
| 4 | chain | 8.69 | **7.66** | 6.79 | 5.84 |
| 8 | chain | 8.83 | **7.76** | 6.91 | 5.85 |
| 16 | chain | 9.98 | **8.28** | 7.25 | 5.84 |

The engine takes the bold ones. Whole passes over f32 and BF16 rows, trees without a draft, take 14.72 and 14.44 ms at 2 rows, 17.27 and 16.19 at 3, 18.34 and 17.27 at 4, 22.26 and 20.56 at 8, and 28.45 and 26.23 at 16. The fidelity against Splash is 96.17%, 95.75%, 95.46% and 95.85% of first choices at 1, 2, 4 and 8 rows, over the mark of 94.51%.

| Rows | Written by | Read by | In BF16 |
| --- | --- | --- | --- |
| Four streams | Embedding, n-gram stage, output products, expert step | First half of each mix | Never, they are sums |
| Low-rank row of a mix | Its first half | Its second half | Never in the buffer between them. The second half rounds it for itself, [also at one row](#the-mixes) |
| Mixed row of a mixer | Second half of a mix | Three or five products of the block | `mixed` |
| The same in blocks 20, 24, 28, 32 and 36 | The same | Those products and the draft | Never, the draft reads f32 |
| Mixed row of the experts | Second half of a mix | Router and shared gate in f32, which also round it for the experts | Never, no dense product reads it |
| Output row of a mixer | Recurrent step or attention | Output product | `gated` |
| Row of the head | Output mix | Head | `head` |

Writing BF16 costs those kernels at most 0.013 ms a pass.

`Choice::over_bf16` holds the choices over such rows, and `Choice::new` those over f32. They are different kernels, so the outputs do not have the same bits. Both stay within the limits below. Three ways to get the weights of a coded matrix are in use:

- **`Mantissa` and `Subnormal`** put a code into the bits of an FP16 number, so that nothing converts an integer. `Mantissa` serves registers too.
- **`Late`** multiplies the codes as int8, and applies the scales to sums of 32 inputs. Only the table's entry for the mixes' matrix of 8,192 to 256 still uses it, and the engine multiplies that one with the mixes' own kernels. `slim` is faster in every other family.

**From three rows on every product over BF16 runs a `slim` kernel, and at two all but the head and Q8_0 2,048 to 64.** Its groups are small and share the inputs in many parts, as Splash's do, and its code is short. A pass's products without the mixes take 4.83, 4.89 and 5.04 ms at 4, 8 and 16 rows in a chain. Splash's kernels take 5.05, 5.10 and 5.26 in the same rounds, and the read 4.56. At two rows `slim` takes 4.75, the kernels in registers 5.47 and Splash's 5.00. At one row it gains nothing. The table above is older and holds the matrices of the mixes too, which the engine multiplies with other kernels.

**A change of kernel costs time in a chain:** at four rows the projections take 0.58 ms more in the order of a pass than sorted by shape. Even copies of one kernel lose time once more than two take turns, so the likely cause is that a kernel's code has to be loaded again.

## The mixes

[`StreamMixes`](compute/src/stream_mix.rs) runs a mix in two halves, [designed in issue #80](https://github.com/ddonofrio/lwie/issues/80).

1. `encode_down` reads the four streams of each row. It leaves the low-rank rows, the stream weights and what the norm needs in a `Scratch`. With `Norm::Given` or `Norm::Before` it first runs a small dispatch for the scales or the normed streams.
2. `encode_up` reads the scratch and the same streams, and writes the mixed row of 2,048 values.

The second waits for the first, so put a barrier between them. All mixes of a pass can share one scratch. The output mix writes no weights.

**Who adds the output of a block** depends on the norm of the pass:

| `StreamMixes::adds(rows)` | The product that ends the block | The next `encode_down` |
| --- | --- | --- |
| `false`, for `Each` and `Once` | Adds into the streams with `encode_add` and the stream weights | Takes `None` |
| `true`, for `Given` and `Before` | Writes a plain row with `encode` | Takes that row as `added` and adds it before it norms |

A caller that always uses `encode_add` and passes `None` stays right with every norm.

**The bits of a mixed row depend on the rows of its pass.** The forms of the norm multiply in another order, and the matrix units round the rows. On the Mac mini the last row of the chain differs between `Each`, `Once` and `Before` at one row already, by 6 to 7 parts in 10 million of its size. So the same token can differ in its last bits between passes of different sizes. The first half also splits its streams in another way at 16 rows than below, which changes the order of its sums. `StreamMixes::alike` has one kernel in registers for every pass, with one norm and one split, so there a row keeps its bits at any number of rows.

**Both halves run in short code in the matrix units**, at every number of rows (`Half::slim`). A SIMD group takes 32 inputs at a time, and the parts take turns. In the second half each threadgroup stores its low-rank rows in BF16, and the units read them there. Whole passes with every expert in memory took this much less device time than with the longer kernels, which used registers at 1 and 2 rows. One code text and two of prose, 51 to 64 passes each, at `c0759c0d`, in milliseconds:

| Second half | 1 row | 2 rows | 4 rows | 8 rows | 16 rows |
| --- | --- | --- | --- | --- | --- |
| 8 SIMD groups, 2 parts | **0.17, 0.15, 0.19** | **0.44, 0.44, 0.53** | 0.57, 0.58, 0.53 | **0.64, 0.69, 0.73** | **0.77, 0.93, 0.79** |
| 16 SIMD groups, 4 parts | 0.15, 0.11, 0.17 | 0.45, 0.46, 0.51 | **0.59, 0.68, 0.64** | 0.70, 0.68, 0.76 | |
| 4 SIMD groups, 1 part | 0.12, 0.12, 0.14 | 0.40, 0.43, 0.45 | 0.45, 0.43, 0.37 | 0.57, 0.59, 0.69 | 0.64, 0.74, 0.66 |
| The usual kernels again | 0.01, -0.06, 0.02 | -0.02, -0.01, 0.03 | -0.01, 0.06, 0.01 | 0.02, -0.05, 0.04 | -0.05, -0.01, -0.01 |

The engine takes the bold ones. The first half has 8 SIMD groups with 8 parts in all of them. With 4 or 16 it lost 0.07 to 0.59 ms of that gain. At 16 rows the sums of 16 SIMD groups leave a threadgroup no memory for its low-rank rows. `Decode::Subnormal` was level with `Mantissa`.

`Norm::DEFAULT` is `Once`. Its first half spreads the four streams of its outputs over groups of their own (`Half::splits`), because the second half sums the streams anyway. With one group for all four streams, its 260 outputs make only 9 groups in the matrix units, for 16 cores. The 80 mixes of the blocks took these milliseconds in runs of 12 rounds, with the longer kernels:

| First half | 1 row | 2 rows | 4 rows | 8 rows | 16 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| A group for the four streams | 1.87 | 2.10 | 2.33 | 2.40 | 2.66 |
| Two or four groups | **1.78** | **2.04** | **2.12** | **2.29** | **2.52** |

Before that change, the norms compared so in the dense part of the 40 blocks, medians of 12 rounds in each of two runs ([journal](../../../.agents/investigations/qwen4-32.md)):

| Norm | 1 row | 2 rows | 4 rows | 8 rows | 16 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Each`: every group of the first half | 7.31, 7.34 | 8.43, 8.44 | 9.69, 9.63 | 10.18, 10.18 | 12.93, 12.95 |
| `Once`: a few groups of the first half, applied in the second | 7.25, 7.30 | **8.18, 8.21** | **9.55, 9.57** | 9.91, 9.91 | 10.92, 10.97 |
| `Given`: a dispatch before leaves the scales | 7.27, 7.32 | 8.32, 8.34 | 9.56, 9.58 | 9.91, 9.85 | 10.71, 10.64 |
| `Before`: it leaves normed streams, as in Splash | **7.17, 7.19** | 8.26, 8.26 | 9.69, 9.58 | **9.86, 9.83** | **10.72, 10.68** |

`Before` led there at one row and at 16, but behind the expert step it was level. In whole passes it lost to `Once` at 1, 4 and 8 rows, by up to 0.31 ms. With plain rows it won 0.16 ms at 16, less than the short code saves there.

A mix in one dispatch, whose groups wait by polling, lost to these at every number of rows.

`encode_up` can store the mixed row in BF16, for products that round their rows anyway. Over the 80 mixes that changed its time by at most 0.01 ms. `StreamMixes::into_bf16` holds those kernels, which the engine takes for [rows in BF16](#rows-in-bf16).

## Correctness

Rows that stay in f32 have a limit of 1e-5 for the largest error over the root mean square of the outputs of its row. The matrix units take rows in BF16 and weights in FP16. The root mean square of their error, over that of their row, has a limit of 5e-3, the measure and the limit of issue #52. Each single error also has a bound of its own: 2^-8 + 2^-11 of the sum of the sizes of the terms that make the value, which is what the two roundings can move. A value whose terms cancel can have a large error next to its row's size without any fault, up to 6.8e-2 on the real model. The expected values are sums in f64.

**The values of a row depend on the number of rows in its pass.** One row goes through registers in every product but the mixes, and from three rows every matrix goes through the matrix units with that rounding. At two, the head and Q8_0 2,048 to 64 still take registers, the second over rows that are BF16 already. So a row of a tree has the bits of its plain step only while both passes use the same choice, even when the kernels after these products keep the bits. Speculation can therefore change a text where two tokens are nearly tied. A fidelity run has to use the mix of passes that the engine runs in service, since plain steps alone never reach the rounded products. `Choice::new` and `Choice::over_bf16` hold the choice of each shape, from the timing.

On a GPU other than the M5 Pro's, `DenseProducts` keeps every pass in registers, and the test of the matrix units says that it was skipped. There a kernel uses groups of at most 256 threads, and a GPU that refuses those gives an error.

Commands are in [the development guide](compute/DEVELOPMENT.md#check-a-kernel-on-the-real-model).
