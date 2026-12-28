# The output head

> **Speeds on this page are provisional**, except those of [whole passes](#whole-passes-with-one-copy). [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

The head of Qwen4-35B-A3B is `output.weight`, a Q6_K matrix of 248,320 rows of 1,680 bytes, 417,177,600 bytes in all. The sampler of the [fixed launch](https://github.com/ddonofrio/lwie/issues/41) needs only the 20 best tokens. This note records how Splash selects them, what an exact selection has to keep, and the bounds that could avoid reading every row. [QWEN4-17](../../../.agents/investigations/qwen4-17.md) holds the question. The engine skips tokens by such a bound in passes of up to 8 rows ([below](#skipping-tokens)).

## How Splash selects

Read in Splash at [`4250b866`](https://github.com/incoai/splash/tree/4250b8664936b2cfb21d556bea517c9dfe1961a8). Nothing was run.

| Step | What it does | Where |
| --- | --- | --- |
| Projection | One matrix product of all the rows of the step with the whole head, into f32 logits. It bounds and skips nothing | `runtime/model/Qwen4ExpTarget.cpp` 406-414, `runtime/ops/Linear.cpp` 284-300 |
| Exclusions | Penalties rewrite logits. An excluded token gets minus infinity. A grammar mask and the stop tokens remove tokens from the row | `runtime/ops/Sampling.cpp` 185-193 and 306-332, `runtime/metal/kernels/decode/sampling.metal` 42-46 |
| Mass | Sums the softmax over the whole vocabulary | `sampling.metal` 118-177 |
| Search | Finds the last token of the distribution without sorting: min_p, then top_k, then top_p | `sampling.metal` 603-668 |
| Draw | Tests the draft's candidates, then draws over the kept tokens in the order of their IDs | `sampling.metal` 693-885 |

A decode step has up to 16 rows for one request (`runtime/metal/abi/ExecutionGeometry.h`, `SPLASH_TARGET_VERIFY_ROWS`), and they share one read of the head. So a bound has to be judged for a whole pass: a head row is read when any row of the step needs it.

The sum over the whole vocabulary has no effect on this launch. With min_p at 0 and top_k at 20, the search takes its mass from the 20 tokens (`sampling.metal` 633-662), and top_p compares with 0.95 of that mass.

## What an exact selection has to keep

1. **The order.** The higher logit comes first, and the lower ID comes first among equal logits (`sampling.metal` 194-219 and 519-524). Zeros of both signs are equal. At temperature 0 the lowest ID among the highest logits wins (`docs/api.md` 383-385).
2. **The ties at the cutoff.** A row whose bound equals the cutoff stays, because it can win by its ID.
3. **The scores of the 20 tokens.** They decide top_p, the test of each draft candidate and the draw. A candidate outside the 20 has probability zero.
4. **The admitted tokens.** Masks, stop tokens and exclusions apply before the selection. The rows that set the cutoff have to be admitted ones, or the cutoff is too high and a valid token is lost. Penalties move logits, so a request with penalties has to move the bounds too or read the whole head. The fixed launch has none.

Equal here means equal to LWIE's own full scoring. Splash adds the same products in another order when a step has other rows (`docs/api.md` 387-391), so its own last bits and its rare ties change between runs. The 98% of [issue #43](https://github.com/ddonofrio/lwie/issues/43) therefore cannot depend on them, and an exact selection adds no difference of its own.

## The bounds

A first pass reads a few bytes of every row and gives each one an upper bound. The exact scores of 20 seed rows give a cutoff, the lowest of the 20. Only the rows whose bound reaches it are read in full. Any 20 admitted seeds give a valid cutoff, and better seeds leave fewer rows.

Write a weight as `scale · (code - 32)`, with one scale for each 16 weights. Let `x` be the hidden row.

| Scheme | First pass reads | Upper bound |
| --- | --- | --- |
| Scales | The multipliers and block scales, 144 bytes | For each 16 weights, the scale times the largest sum that any codes from -32 to 31 give |
| Norms | One stored norm for each 16 weights, 132 bytes | The sum of the products of both norms |
| Planes, `k` bits | The `k` high bits of each code and the scales, `256k + 144` bytes, and 16 bytes of stored norms | The score with the low bits at their middle, plus the norm of the remainder times the norm of `x` in each block of 256 |
| Planes with `d` directions | `d + 4` stored bytes more | As above, after the products of the remainder with `d` fixed directions join the estimate. The norms cover only what the directions leave |

The last scheme uses the fact that the hidden rows of a model can share a few strong directions. The bound multiplies norms, so a strong direction in `x` loosens it for every row. A stored product along that direction replaces its part of the bound with its value. The directions come from other text than the measured one. With `k` at 0 this scheme reads no code at all.

The file keeps only the two high bits of a code apart from the others. Every other split needs the head stored in planes when it loads, in place of the file's layout, as Qwen3.5 does with its Q8_0 head.

A row that survives reads the bytes that the first pass left. A split into planes without directions therefore reads at most 1% more than full scoring, even when nothing is pruned. Stored products and norms are extra bytes, so in the worst case the other schemes add them to the whole head.

| Scheme | First pass, bytes for each row | Share of the head | Memory beside the head |
| --- | ---: | ---: | ---: |
| Norms | 132 | 7.9% | 33 MB |
| Scales | 144 | 8.6% | 0 |
| 0 bits, 256 directions | 276 | 16.4% | 69 MB |
| 1 bit | 416 | 24.8% | 4 MB |
| 1 bit, 128 directions | 548 | 32.6% | 37 MB |
| 2 bits | 672 | 40.0% | 4 MB |
| 2 bits, 32 directions | 708 | 42.1% | 13 MB |
| 2 bits, 128 directions | 804 | 47.9% | 37 MB |
| 3 bits | 928 | 55.2% | 4 MB |
| 3 bits, 32 directions | 964 | 57.4% | 13 MB |
| 4 bits | 1,184 | 70.5% | 4 MB |
| 5 bits | 1,440 | 85.7% | 4 MB |

These are the least that each scheme can read. The rows that survive come on top.

The schemes also work one after another. A row that survives two high bits can read a third or a fourth one next, get a tighter bound, and read its last bits only if it survives again. The planes hold each bit once, so a chain repeats no code byte. Each scheme of a chain adds its own stored norms.

[The tool](compute/src/head.rs) computes the bounds in f32 and f64 with a margin for rounding, so they hold for the f32 score of the [scalar reference](compute/REFERENCE.md). The margin counts the roundings of the reference's 16 partial sums. A kernel with another order of sums needs its own margin, and it has to score the surviving rows with the arithmetic of its full scoring to keep the same f32. [Its tests](compute/tests/head.rs) compare each scheme with full scoring.

## Measure on the real head

It needs the first file of the model and a record of the scalar reference with at least two sequences.

```sh
cargo run --release --locked --example head_bounds -- MODEL-00001-of-00002.gguf RECORD --last 512 > head-bounds.tsv
```

Half of the sequences, the first ones, only give the directions. `--calibrate N` changes how many. The others are measured. The program scores every row, stops if a scheme loses one of the 20 tokens, and stops if its selection differs from the `top20.tsv` of the record. It prints a line for each route, which is one scheme or a chain of them, with each source of seeds and number of rows in a pass.

| Seeds | Cutoff from |
| --- | --- |
| `first pass` | The 20 rows with the best estimates |
| `previous` | The 20 best tokens of the token before the pass, the only selection that is known when the pass starts |
| `best` | The 20 best tokens themselves, the limit for any other source |

The columns are the passes, the bytes stored beside the head, the median, 90th percentile and maximum of the rows that a pass reads in full, the mean bytes of a pass and their share of the head.

## Results on the real head

Measured on the Mac mini on 2026-12-24 at `d9fe5ed`, on rows that the [scalar reference](compute/REFERENCE.md) recorded with int8 keys and values. No scheme lost one of the 20 tokens, and every selection with a line in `top20.tsv` equals it.

| Record | Fits the directions | Measured | Selections compared |
| --- | --- | ---: | ---: |
| Short | Two texts | 2,133 tokens of two texts | 2,055 |
| Long | One code and one prose text, about 8,300 tokens each | 12,511 tokens: 8,312 of code and 4,199 of prose | 12,286 |

Mean share of the head's bytes that a pass reads in the long record, with seeds from the first pass. Stored norms and products count as bytes read. The lowest of each column is in bold.

| Route | 1 row | 4 rows | 8 rows | 16 rows | Memory beside the head |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 bits, 32 directions, then 4 bits | **67.2%** | 72.7% | 75.5% | 78.3% | 17 MB |
| 3 bits, then 4, then 5 | 67.7% | **71.4%** | **72.9%** | **74.3%** | 12 MB |
| 3 bits, then 4 | 68.1% | 72.4% | 74.5% | 76.8% | 8 MB |
| 2 bits, then 3, then 4 | 71.0% | 76.1% | 79.0% | 82.3% | 12 MB |
| 4 bits | 71.1% | 72.3% | 73.5% | 75.1% | 4 MB |
| 2 bits, then 4 | 73.0% | 75.8% | 78.3% | 81.5% | 8 MB |
| 3 bits, 32 directions | 82.8% | 94.2% | 98.2% | 100.7% | 13 MB |
| 5 bits | 85.7% | 85.7% | 85.8% | 85.8% | 4 MB |
| 3 bits | 89.2% | 97.4% | 99.3% | 100.2% | 4 MB |

- **Short texts agree.** There the lowest shares are 66.2%, 70.7%, 72.1% and 73.4%, from the same two routes.
- **What saves nothing.** Scales, norms, one or two bits, and 256 directions without codes keep nearly every row, so they read as much as full scoring or more.
- **Why four bits.** Three bits leave a median of 196,073 of the 248,320 rows for one hidden row. Four leave 2,529, and five leave 137. The bytes of the fourth bit are therefore nearly always read, and they set the floor near 70%.
- **The token before is a poor seed.** Only 3.3 of the 20 best tokens were among the best of the token before (2.8 in the short texts). With those seeds the best route still reads more than 94% of the head.
- **Better seeds would add little.** With the 20 best tokens themselves as seeds, the lowest shares are 66.3%, 70.7%, 72.2% and 73.4%. What remains is the looseness of the bounds.

So the best routes save 32.8%, 28.6%, 27.1% and 25.7% of the bytes for passes of 1, 4, 8 and 16 rows. If the full scoring reads at the 307 GB/s that Apple states, that is worth at most 0.45, 0.39, 0.37 and 0.35 ms, or 1.4% to 1.8% of a 24.4 ms cycle, the mean that Splash logged on 2026-12-22 in the uncontrolled run of [issue #41](https://github.com/ddonofrio/lwie/issues/41). A slower full kernel would leave more to save. These times are computed from bytes. The arithmetic of the bounds, the wait between stages and the scattered reads of the survivors come out of it.

Four bits in one stage read 0.6 to 0.8 points more than the best route at 8 and 16 rows, and have two stages fewer. It is the simplest one to try first in a kernel.

## The head of the engine

[`Head`](compute/src/output/head.rs) turns the final rows of a pass into the best tokens of each. Journal entry [QWEN4-38](../../../.agents/investigations/qwen4-38.md), [issue #86](https://github.com/ddonofrio/lwie/issues/86).

1. **Scores.** Up to 8 rows and 240 selected tokens in all, estimates of all tokens and exact scores of [those that can be among the best](#skipping-tokens). Beyond that, one [dense product](dense-products.md) with the whole head.
2. **Selection on the GPU.** [Two kernels](compute/src/output/select.metal) give the best `keep` tokens of each row with their scores, up to 128, with an optional mask of admitted tokens. The order is the one [above](#what-an-exact-selection-has-to-keep). The selection adds no error: it equals a full sort of the same scores.
3. **Sampler on the CPU.** [`Settings::odds`](compute/src/output/sampler.rs) applies temperature, min_p, top_k and top_p, and `draw` takes a token with a uniform number. `Uniforms` gives that number from the seed, the position and the number of the draw, so a request repeats, and the draw of a row does not depend on the pass that computed it. The odds are those of Splash. Its random numbers and the order of its draw differ, so the same seed gives another text there.

The caller sees the selection only, so another way to find the same tokens can replace the scoring. `Head` holds the scores and keys of 16 rows, and the norms, 20.5 MB.

### Skipping tokens

The four high bits of each code with its scales are 70% of the head. A product with them gives an estimate of every score, and a stored norm bounds what the two low bits can add. The 20 best estimates get their exact scores, whose lowest is the cutoff. Only the tokens whose estimate and bound reach it read their low bits. [The code](compute/src/output/head.rs) gives the steps and the margin for rounding. The score of a token is the same whether others are skipped or not, so the selection keeps every bit of that formula.

**One copy in two parts.** [The head](compute/src/output/parts.rs) is stored with the high bits first, in the order of the dense products, and the low bits behind them, token by token. Together they take the bytes of the file. The norms add 4 MB, two or three slots. A second copy of the head would cost about 190 expert slots, which is worth more than the bound saves. So every reader takes the two parts:

| Reader | What it reads |
| --- | --- |
| Passes of up to 8 rows | The high bits, and the low bits of the tokens that stay |
| Passes with more rows or tokens, and `encode_scores` | Both parts in one product, with the bits that the arranged matrix gives |
| [The draft](draft.md) | Both parts. `Tuning::low_bits` leaves out the low ones, which makes its scores estimates. Without them the run takes 1.44 ms and not 1.55, but guesses change, and what that costs in kept tokens is not counted. So it stays on |

**Two formulas by the size of a pass.** While a pass can skip, a score is its estimate plus the sum over its low bits. A larger pass sums both parts at once. The two round differently in the last bits. So when two scores nearly tie, a position can get another 20th token in a pass of 9 rows than in one of 8. An engine with the head in registers uses the first formula at every size.

`Engine::scores` needs `Form::scored` at `Scored::All`, which gives every token its exact score by the same formula and is slow.

Milliseconds that the head and its selection add behind 90 other products of a pass, on the Mac mini at f451b2c4, medians of 64 passes over recorded texts. "Whole head" is the arranged one in a copy of its own:

| Rows | Whole head | Two parts, skipping | Change | Reading the high bits alone |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.43 | 1.08 | -0.35 | 0.97 |
| 2 | 1.45 | 1.11 | -0.34 | 0.97 |
| 4 | 1.47 | 1.17 | -0.30 | 0.97 |
| 8 | 1.51 | 1.28 | -0.24 | 0.97 |
| 16 | 1.60 | 1.63, without skipping | +0.04 | |

- **Same selection.** On 256 passes at each size it had every bit of the one without skipping.
- **Text matters.** At 8 rows one of the two prose records gains only 0.11 ms, because more tokens stay.
- **The kernels stay.** No other one was faster at 16 rows. The best product over both parts takes 1.55 ms there and the selection about 0.09, which is what the head takes now. At 1 to 8 rows the estimate takes 0.98 to 1.03 ms, against 0.97 for reading its bytes.
- **Many tokens cost more.** With the best 128 in place of 20, skipping gains 0.10 ms at one row and loses 0.02 at 2, 0.28 at 4 and 0.81 at 8. So a pass skips only while its rows times its tokens stay within 240, for example 30 tokens at 8 rows. That limit is interpolated between the two sizes, not timed.

#### Whole passes with one copy

Milliseconds from the call to the result, for the rows of a tree. Mac mini with M5 Pro on 2026-12-26, [steady testbed](../../../benchmarks/steady.md), fan at its maximum, High Power. Main at 467d973e with the arranged head against ddfe27da with the two parts. Each figure is the mean of four processes, and a process gives the median of 64 passes on a sweep up and one down. The order was `ABBA BAAB`, and all eight runs were accepted:

| Rows | Arranged head | Two parts | Change | Range of equal runs, arranged | Two parts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.812 | 11.457 | -0.355 | 0.035 | 0.069 |
| 2 | 13.440 | 13.130 | -0.311 | 0.044 | 0.044 |
| 3 | 14.732 | 14.476 | -0.256 | 0.034 | 0.078 |
| 4 | 15.607 | 15.329 | -0.277 | 0.042 | 0.033 |
| 5 | 16.429 | 16.207 | -0.222 | 0.024 | 0.137 |
| 6 | 17.214 | 17.002 | -0.212 | 0.041 | 0.026 |
| 7 | 17.714 | 17.514 | -0.200 | 0.052 | 0.066 |
| 8 | 18.180 | 18.026 | -0.153 | 0.023 | 0.077 |
| 9 | 19.513 | 19.572 | +0.059 | 0.043 | 0.040 |
| 10 | 19.975 | 20.040 | +0.065 | 0.040 | 0.039 |
| 11 | 20.401 | 20.444 | +0.043 | 0.029 | 0.055 |
| 12 | 20.852 | 20.860 | +0.008 | 0.152 | 0.048 |
| 13 | 21.369 | 21.413 | +0.044 | 0.019 | 0.042 |
| 14 | 21.834 | 21.903 | +0.069 | 0.032 | 0.138 |
| 15 | 22.217 | 22.266 | +0.049 | 0.110 | 0.091 |
| 16 | 22.684 | 22.732 | +0.048 | 0.041 | 0.040 |

- **Up to 8 rows** every change is larger than the range of equal runs. Passes that hold copies of one token gain 0.37 to 0.23 ms.
- **From 9 rows on** the loss is at most 0.07 ms. It is resolved at 9, 10, 13 and 16 rows of a tree, and nowhere with copies of one token.
- The store was filled before and the text had been read, so few experts were missing.
- Not repeated on the testbed: the draft's run, which took 0.02 to 0.04 ms longer with two parts in the earlier runs.

**Passes of 9 to 16 rows keep the small loss.** They already skip nothing. Their older form is a product over tiles that hold the four high bits and the two low ones of 32 tokens side by side, and the parts hold them up to 290 MB apart. One copy has one of the two orders. Both would take 417 MB more, about 190 expert slots, and moving 127 MB between passes would take longer than a pass loses. Low bits in tiles would not serve the smaller passes, which read them for single tokens. In sampled replies on three texts such passes were 1.1% to 1.6% of the cycles at 4,000 to 97,000 tokens, and 6.0% at 1,000 tokens with 6,614 expert slots ([issue #220](https://github.com/ddonofrio/lwie/issues/220)). At 0.07 ms each that is less than 0.005 ms a cycle, against a gain of 0.15 to 0.36 ms in the others.

Splitting the head takes 150 MB for a moment while the engine loads, in a Metal buffer that goes back at once. When it was memory of the process, the allocator kept it, and the engine ended with 18.88 GB against 18.73. With the buffer it ends with 18.68 GB, with 9,349 expert slots.

**Fidelity.** On the Mac mini at f451b2c4, over 4,096 positions, with the scores of the two parts. Both sizes used the first formula, so the gate has not run in passes of 9 to 16 rows. The second gives the bits of the arranged head. Both sizes pass [the gate](../../../benchmarks/qwen4-fidelity.md):

| Rows of a pass | Same first choice | Overlap of the odds |
| ---: | ---: | ---: |
| 1 | 95.95% | 96.30% |
| 8 | 95.51% | 96.12% |
| Mark | 94.51% | 95.07% |

### Times

GPU milliseconds that each part adds to a command which first reads 64 MB, on the Mac mini at e5f3fa1, medians of 24 rounds. A second run gave the same within 0.02 ms.

| Rows | Scores | Scores in registers | Best 20 | Scores and best 20 | Reading the head |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.395 | 1.386 | 0.036 | 1.426 | 1.398 |
| 2 | 1.396 | 1.395 | 0.037 | 1.432 | 1.379 |
| 4 | 1.676 | 1.862 | 0.041 | 1.719 | 1.379 |
| 8 | 1.788 | 3.686 | 0.057 | 1.845 | 1.379 |
| 16 | 2.011 | 8.468 | 0.088 | 2.095 | 1.379 |

Splash's head product takes 1.41 ms at one row, by [its profile](splash-profile.md) and not in a run beside this one. The best 64 take 0.075 ms at one row and 0.125 at 16. The sampler takes 2.6 µs for 16 rows on the CPU.

The kernel of the product at 8 and 16 rows was first chosen from times alone in a command, and was about 0.37 ms slower after other work. A screen of 16 choices of the matrix units at 4d729b2, two runs of 24 rounds, gave:

| Rows | Choice | After a read | Alone |
| ---: | --- | ---: | ---: |
| 8 | 4 SIMD groups, 2 parts, spread (in use before) | 2.275 · 2.276 | 1.894 · 1.900 |
| 8 | 4 SIMD groups, 4 parts | 1.782 · 1.767 | 1.937 · 1.934 |
| 8 | 8 SIMD groups, 8 parts, spread (in use) | 1.798 · 1.793 | 1.958 · 1.963 |
| 16 | 4 SIMD groups, 2 parts, spread (in use before) | 2.371 · 2.361 | 2.017 · 2.019 |
| 16 | 4 SIMD groups, 4 parts | 1.914 · 1.917 | 2.076 · 2.066 |
| 16 | 8 SIMD groups, 8 parts, spread (in use) | 2.022 · 2.021 | 2.166 · 2.166 |

The head now takes 8 SIMD groups with 8 spread parts at both sizes, about 0.48 ms faster at 8 rows and 0.34 at 16. 4 SIMD groups with 4 parts are as fast or faster after a read, but not [behind the real projections in a chain](dense-products.md#the-head), and their gain fell to 0.04 to 0.08 ms in some rounds. At 4 rows the choice stays. The cause of the difference is open.

### The error of the scores

The selection is exact for the scores that it gets. Those of one and two rows come from registers, with a limit of 1e-5 for their largest error. From three rows the dense product takes the matrix units, which round the rows to BF16 and the weights to FP16, with a limit of 5e-3 for the root mean square. So a row that is checked in a wide pass has other scores than in its plain step, and tokens with nearly equal scores can change places, enter the 20 or change the draw. The error of no other product reaches the tokens so directly.

At e5f3fa1, before the head skipped tokens, the checks `output` and `output-registers` compared both units with the scalar head on 29 rows of a short chat prompt:

| Unit | Mean error | Largest error | Other token among the 20 places | Same first token | Overlap of the odds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Registers | 1.9e-7 | 2.3e-6 | 0 of 580 | 29 of 29 | 1.000000 |
| Matrix units | 1.2e-3 | 9.2e-3 | 33 of 580 | 29 of 29 | 0.999216 |

The matrix units save 0.19, 1.9 and 6.5 ms at 4, 8 and 16 rows, so the head takes them there. 29 rows are few, so the fidelity run of the plain engine and of the verify pass has to judge the whole engine at the sizes of pass that it uses.

### How the selection stays exact

The vocabulary is cut into blocks of 32 tokens, and the blocks into groups of 32. The first kernel writes the best score of each block. The second one takes the best `keep` groups, the best `keep` blocks in them and the best `keep` tokens in those. A part that is left out has `keep` parts before it, and the best token of each of those comes before all of its own. So the work is the same for any scores, and no list can overflow. Scores are compared as integers, which the math mode of the compiler does not change.

### Requests with a large top_k

The device selects up to 128 tokens, the most that the [SDK](../../../sdk/README.md) accepts for top_k ([issue #126](https://github.com/ddonofrio/lwie/issues/126)). `Settings::kept` gives the number for a request, and at temperature 0 it is one, whatever top_k says. A request without top_k gets the 20 of the profile. The lists of 64 parts fill 24 of the 32 KiB that a threadgroup has, so above 64 the parts take two turns, and a last turn merges the best of both. The best tokens of a pass take, in GPU milliseconds as [above](#times), at d0f0cc4, medians of 24 rounds and the larger of two runs:

| Rows | Best 20 | Best 64 | Best 65 | Best 128 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.038 | 0.073 | 0.079 | 0.143 |
| 2 | 0.038 | 0.075 | 0.081 | 0.144 |
| 4 | 0.042 | 0.079 | 0.084 | 0.148 |
| 8 | 0.058 | 0.094 | 0.100 | 0.163 |
| 16 | 0.089 | 0.125 | 0.131 | 0.194 |

The two runs differ by at most 0.001 ms. So a request with the largest top_k costs 0.11 ms a pass more than one with 20, and the best 20 keep the time they had before the change.

**top_k 0, or above 128** ([issue #147](https://github.com/ddonofrio/lwie/issues/147)). The device selects the best 128 tokens, and a third kernel, `lwie_whole_weight`, adds the weights of the whole vocabulary relative to the best token. `Settings::odds_within` then knows between which two values the sum lies that top_p measures. If top_p cuts at the same token for both, the 128 hold every token that can be drawn, and their odds are those of a full sort. Otherwise the host reads the scores of that row and sorts only as many as it needs (`Settings::odds_of`). A pass of a request with top_k 1 to 128 runs the same kernels as before.

**Nothing cut**, which is top_k 0 with top_p 1. Every token can be drawn, and listing them all takes about 27 ms a row on the CPU of a Linux machine. `Settings::odds_with_one_other` gives the best 128 and one other token instead, drawn by its share among the others and with the odds of all of them. The draw, and the test of a guess, then give every token its true odds on average over that draw. It adds no error but rounding, and takes 0.8 ms on the same machine. Splash selects on the device here too (`runtime/ops/Sampling.cpp:21-26` at `4250b866`).

**Not measured yet:** the time of the third kernel and of the host on the M5 Pro (`head_time`, arm `Whole`), and in how many rows of real text the 128 are not enough.

### Penalties

A request with a penalty changes the scores of the tokens that its text already has, before the selection and at temperature 0 too. The rule is that of Splash (`runtime/metal/kernels/decode/sampling.metal:603-668` and `runtime/ops/Sampling.cpp:113-134` at `4250b866`):

- The repetition penalty divides a positive score and multiplies a negative one, for each token of the prompt or the reply.
- Then the frequency penalty times the number of times that the reply has the token, and the presence penalty once, are taken away.
- There is no window. The prompt counts only as a mark, and every token of the reply is counted (`Sampling::rebuildPenaltyWords`, `runtime/ops/Sampling.cpp:113-135`, and `countPenaltyTokens`, 138-143). So the profile has no `penalty_last_n`.

[`History`](compute/src/output/penalties.rs) lists each token of the text once, with its count. A row that tests a guess has a text of its own, so the tokens of its path have entries of their own, and those of its siblings do not count. The kernel [`lwie_penalize`](compute/src/output/penalties.metal) changes the scores in place, one thread for each entry and row. The selection, the weight of the vocabulary and the host then all read the changed scores, so a token that a penalty lifts into the best ones is found.

**These passes read the whole head.** A bound on the scores before a penalty says nothing about those after it, and a request that can draw any token needs all of them. So with a penalty, or with a wider top_k, `Head::encode_all` takes the product with both parts and skips no token.

A request without penalties encodes the same commands as before. One with them holds 2 MB more and waits twice more in the head. The draft does not know the penalties, so a strong one makes more of its guesses fail. That costs speed and changes no reply. **Not measured yet:** the time on the M5 Pro (`Penalize` in the example `head_time`), and the tokens that a pass gives with common values (`--repeat 1.1` in the example `speculate`).
