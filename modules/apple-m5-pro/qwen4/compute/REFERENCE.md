# The scalar reference

[The reference](src/reference/mod.rs) runs the trunk of Qwen4-35B-A3B and the model's own prediction block in f32 on the CPU. It is slow and plain on purpose. Device code is compared with it, and it records what the tickets after [issue #48](https://github.com/ddonofrio/lwie/issues/48) read. It takes one text sequence from its start and no images.

## Sources

Every formula of the trunk was read in two places: llama.cpp at `7b923e60af99239b876f33c192b736623ab573cf` and Splash at `4250b8664936b2cfb21d556bea517c9dfe1961a8`. Lines refer to those revisions. Unless another file is named, llama.cpp lines are in [`src/models/qwen4exp.cpp`](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/models/qwen4exp.cpp) and Splash lines are under [`runtime/metal/kernels`](https://github.com/incoai/splash/tree/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels).

| Stage | Formula | llama.cpp | Splash |
| --- | --- | --- | --- |
| Start | Four streams `x[s]`, each a copy of the token's embedding | 507-512 | `shared/hyper_connection.metal` 335 |
| Mix, norm | `n[s] = x[s] / sqrt(mean(x[s]²) + ε) · norm[s]` | 377-384 | `shared/hyper_connection.metal` 84, 166 |
| Mix, output | `low = silu(down·n / 4)`, then `mean over s of n[s] · sigmoid((up·low)[s])` | 388-427 | `shared/hyper_connection.metal` 247-251, 274-285 |
| Combine | `x[s] += 2 · sigmoid(inject[s]·n / 4) · output` | 437-464 | `shared/hyper_connection.metal` 51, 100 |
| N-gram rows | XOR of `token · multiplier` over 2 and 3 tokens, modulo each head's size, plus its offset. An end token cuts the window | 1635-1660 | `runtime/model/Qwen4Steps.cpp` 492-518 |
| N-gram gate | `g[s] = sigmoid(sign(d) · sqrt(max(abs(d), 1e-6)))` for `d = key[s]·query[s] / sqrt(2048)`, both normed. The gated row is `value · g[s]` | 1746-1771 | `shared/ngram_embedding.metal` 54-65 |
| N-gram convolution | Four taps, three tokens apart, over the normed gated rows. `x[s] += gated[s] + silu(convolution)` | 1773-1822 | `shared/ngram_embedding.metal` 78, 100-133 |
| Recurrent, inputs | Four causal taps and silu over queries, keys and values. Queries and keys divided by `sqrt(sum(x²) + ε)` | 1422-1480, `src/models/models.h` 14-18 | `common/gdn_primitives.h` 62-72, `common/gdn_decode.h` 226-236 |
| Recurrent, gates | `β = sigmoid(b)`, `decay = exp(softplus(α + bias) · a)` | 1407-1415 | `common/gdn_primitives.h` 74-97 |
| Recurrent, state | `S *= decay`, `S += β (v - S·k) kᵀ`, output `S·q / sqrt(128)`. Value head `h` reads key head `h mod 16` | `ggml/src/ggml-cpu/ops.cpp` 11381-11512 | `common/gdn_decode.h` 335-342, `common/gdn_primitives.h` 99-107 |
| Recurrent, output | Normed row `· sigmoid(z)`, then the output matrix | 724-734, 1490-1500 | `common/gdn_primitives.h` 136-138 |
| Block keys | Mean of the raw keys of four tokens, normed, rotated to the first one's position | 1000-1026 | `shared/block_indexer.metal` 150-167 |
| Block scores | `sum over heads of max(q·k, 0) / sqrt(128)` | 1087-1097 | `shared/block_indexer.metal` 480-493 |
| Block choice | The best 512 complete blocks, and the tokens after the last complete one. Among equals the earlier block wins | 1099-1190 | `shared/block_indexer.metal` 676-698 |
| Rotation | 32 pairs `(i, i + 32)`, angle `position · 10⁷^(-i/32)`. The rest of the head stays | 1325-1326, `ggml/src/ggml-cpu/ops.cpp` 6381 | `common/target_rope.h` 14-18 |
| Attention | Normed and rotated queries and keys, `softmax(q·k / 16)` over the chosen tokens, each head `· sigmoid(gate)` | 1300-1357 | `common/attention_gate.h` 9-35 |
| Routing | The best 8 of 256 scores, the lower index first among equals, weighted by the softmax of those 8 | `src/llama-graph.cpp` 2431-2596 | `shared/moe.metal` 13-22, 121-131 |
| Experts | `down·(silu(gate·x) · (up·x))` for each, plus the shared one `· sigmoid(router·x)` | 1515-1553, `src/llama-graph.cpp` 2596-2848 | `shared/moe_gguf.metal` 179-181, `shared/moe.metal` 456-471 |
| Index keys in BF16 | With `Int8Bf16`, the nearest BF16 value of each block key, the even one from the middle | none | `shared/block_indexer.metal` 73-86 |
| Int8 keys and values | For each token, head and side, `code = round(x · 127 / m)` with `m = max(abs(x))`, read back as `code · (m / 127)` | none | `common/attention_store.h` 57-61, 108-113 |

`ε` is 1e-6. The norms of the file already hold one plus the trained weight.

Text gives the three position axes the same value, so the way the axes share the 32 pairs changes nothing.

## The prediction block

Block 40 reads the token that the trunk has just chosen and guesses the one after it. Splash never loads it, so llama.cpp is the only source. Lines without a file are in `src/models/qwen4exp.cpp`, and `common/speculative.cpp` drives the block.

| Stage | Formula | llama.cpp |
| --- | --- | --- |
| Pairing | The row at position `p` reads token `p` and the four streams `h` that the trunk gives after its last block at position `p - 1`. The first row reads zeros | `common/speculative.cpp` 2078, 2174-2212 |
| Input | `x[s] = projection · [embedding normed ; h normed, stream s]`. One root mean square covers the four streams of `h`, unlike the norms of a mix | 333-334, 649-660 |
| Block | Mix, sparse attention, combine, mix, experts and combine, as a block of the trunk with its own keys and values | 663-671 |
| Head | The block's own final mix, then the trunk's output matrix | 680-689 |
| Next step | The same block at the next position, with the block's own streams as `h` | 673-678, `common/speculative.cpp` 2320-2321, 2368, 2424-2425 |

`Reference::draft` runs drafts from every prefix of a text. A draft of the text's prefix of `start` tokens attends to the rows of that prefix, which read the trunk's streams, and to its own rows. Each step reads the token that the text holds, not the one that the block guessed. A guess is only used while every guess before it equals the text, so these rows answer for a greedy draft over greedy text too.

The int8 mode also codes the keys and values of this block. That is LWIE's own choice and has no outside source: Splash does not load the block, and llama.cpp keeps floats. Figures from drafts must name the mode.

## Order of the sums

The result has the same bits for any number of threads, because each output value is computed by one thread in a fixed order.

- **Products of two rows.** Matrix rows, norms and attention scores use 16 partial sums. Sum `i` takes the products whose index is `i` modulo 16, in order, and the sums are added from the first to the last. Each product is rounded before it is added.
- **Streams, taps, tokens and experts.** Streams go from the first to the last, taps from the oldest, attended tokens in text order, and experts from the best to the last with the shared one at the end.
- **Rotation.** Angles are computed in f64. Their cosine and sine are rounded to f32.

The exponential, the logarithm and the trigonometric functions come from the host's library, so the last bits can differ between macOS and Linux.

## Known differences from Splash

These are choices of Splash that the reference does not repeat. [The comparison on the real file](../../../../benchmarks/results/qwen4-reference/README.md) shows that each one changes the model's choices by about as much as the whole distance to Splash. Repeating them did not bring the reference clearly closer to Splash.

- Splash rounds many intermediate rows to bf16. The reference keeps f32. Its int8 mode codes the f32 rows, where Splash codes bf16 rows.
- Splash divides a recurrent query or key by `sqrt(mean(x²) + ε)` and then by `sqrt(128)`. That makes its `ε` 128 times larger than the one of llama.cpp and of the original model. The reference follows those two. The difference matters only for rows close to zero.

## Weights

Both files are mapped read-only and the system loads the pages that are read. Each matrix row is decoded when it is used. A block reads the experts that its tokens chose and leaves the others on disk. A decoding error names its tensor.

Memory grows with the length of the sequence. The largest rows are 12,288 values for each token, so sequences of a few thousand tokens fit easily.

## Fewer bits

`--bits FAMILIES:WAY` reads Q8_0 matrices of the 40 blocks with fewer bits, to measure what the model loses ([QWEN4-63](../../../../.agents/investigations/qwen4-63.md)). Without the option every matrix is read as the file holds it. The option can be repeated, and a later one replaces an earlier one for the same matrix.

- **Families.** `outputs` (attention and recurrent), `mixes` (the first half of each mix), `attention` (queries, keys and values), `shared` (the shared expert), `gates` (the recurrent beta and alpha) and `all`. Join several with `+`.
- **Ways.** `drop6` and `drop4` keep the first bits of each code, rounded to the nearest. `fit4`, `fit5` and `fit6` make new scales and minimums. `fit4` and `fit5` give the weights that llama.cpp's Q4_K and Q5_K encoders make without an importance matrix.

[The code](src/reference/coarse.rs) keeps each changed matrix in memory, 1.0 GB for `all`.

## Records

[The example](examples/reference.rs) runs sequences of token IDs and writes a folder.

```sh
cargo run --release --locked --example reference -- MODEL-00001-of-00002.gguf sequences.txt FOLDER --key-values int8 --draft 7
```

`--key-values int8-bf16` keeps the index keys in BF16 too, as the engine does. The choice of blocks past 2,051 tokens can then differ from that of the other two modes.

| File | Contents |
| --- | --- |
| `sequences.txt`, `records.txt`, `logits.f32` | Each scored prefix and its logits, in the layout of Splash's `dev/benchmarks/logit_compare.py` |
| `top20.tsv` | Sequence, prefix length and the 20 best `token:logit` pairs |
| `experts.u16`, `expert-weights.f32` | For each token and block, the 8 experts, best first, and their weights |
| `next-experts.u16`, `next-scores.f32` | For each token and each block `b` from 0 to 38, the 16 experts that the router of block `b + 1` scores highest for the row that the experts of block `b` read, best first, and their scores before the softmax |
| `hidden.f32` | For each token, the 2,048 values that the head reads |
| `residual.f32` | For each token, the 8,192 values of the four streams before the final mix, which the prediction block reads |
| `block-19.f32` to `block-35.f32` | For each token, the output of blocks 19, 23, 27, 31 and 35 as the DFlash2 draft reads it |
| `draft-top20.tsv` | With `--draft DEPTH`: sequence, start, depth and the 20 best `token:logit` pairs of the prediction block. The line scores the same token as the line of `top20.tsv` with prefix `start + depth - 1` |
| `draft-experts.u16` | The 8 experts of each line of `draft-top20.tsv`, best first |

Splash reads experts ahead with the guess in `next-experts.u16` (`runtime/model/ExpertStore.hpp`, read-ahead). It ranks them by the sum of their routing weights over the rows of a pass, and the softmax of a row's first 8 scores gives its weights.

The draft of this model reads the mix that the next block's mixer reads (Splash, `runtime/model/Qwen4Exp.hpp` 166-200 and `Qwen4ExpTarget.cpp` 296-299). The mean of the streams, which llama.cpp gives to drafts, is another quantity.

The scores of a real prefix take about 1 MB. `--shortest N` leaves out prefixes with fewer than `N` tokens, and drafts that begin before them. `--record compact` leaves out `logits.f32`, `residual.f32` and the block files, and keeps the rest. Each step of `--draft` costs one more block and one more pass of the head for each prefix.
