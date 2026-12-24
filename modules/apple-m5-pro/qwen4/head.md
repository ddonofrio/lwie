# The output head

The head of Qwen4-35B-A3B is `output.weight`, a Q6_K matrix of 248,320 rows of 1,680 bytes, 417,177,600 bytes in all. The sampler of the [fixed launch](https://github.com/ddonofrio/lwie/issues/41) needs only the 20 best tokens. This note records how Splash selects them, what an exact selection has to keep, and the bounds that could avoid reading every row. [QWEN4-17](../../../.agents/investigations/qwen4-17.md) holds the question. On recorded rows of the real model, the best bounds read [67% to 74% of the head](#results-on-the-real-head). No kernel exists yet and nothing was timed.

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
