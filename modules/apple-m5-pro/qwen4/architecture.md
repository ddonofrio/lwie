# Qwen4-35B-A3B · architecture reference

[Back to the Qwen4 design](README.md)

This note specifies the forward pass that a binder and a scalar reference implement. It says what the model computes. Where the time goes on this machine, and where LWIE can run it faster, is the subject of [the opportunities note](opportunities.md). Two implementations were read for every statement here, Splash 1.9.1 and llama.cpp. Where one of them is the only source, the line says so.

| Pinned source | Revision | Files read |
| --- | --- | --- |
| Splash | [`4250b866`][splash] | [`Qwen4Exp.hpp`][q4h], [`Qwen4Exp.cpp`][q4c], [`Qwen4ExpTarget.cpp`][q4t], [`Qwen4Steps.cpp`][q4s], [`GgufImage.cpp`][gguf], [`hyper_connection.metal`][hck], [`ngram_embedding.metal`][ngk], [`block_indexer.metal`][bik], [`MoE.hpp`][moe] |
| llama.cpp | [`fb681a34`][llama] | [`src/models/qwen4exp.cpp`][lq4] |

**Open check.** The published `config.json` and the GGUF header were out of reach: the study host has no route to Hugging Face. [The header of the file on the device](opportunities.md#what-each-task-needs-from-the-device) is compared with the tables below before any code is written. A mismatch reopens this note.

## Sizes

GGUF architecture `qwen4exp`. Checkpoint model type `qwen4_moe_text`.

| Symbol | Value | GGUF key under `qwen4exp.` |
| --- | ---: | --- |
| Layers `L` | 40 | `block_count` |
| Hidden width `H` | 2,048 | `embedding_length` |
| Vocabulary `V` | 248,320 | tokenizer |
| Residual streams `S` | 4 | `hyper_connection.count` |
| Hyper rank `R` | 256 | `hyper_connection.low_rank` |
| Attention layers | every fourth: 3, 7, …, 39 | `full_attention_interval` = 4 |
| Attention | 16 query heads, 2 key/value heads, head width 256 | |
| Recurrent mixer | 16 key heads, 32 value heads, head width 128 | `ssm.*` |
| Experts per layer `E` | 256 routed + 1 shared | `expert_count` |
| Experts per token `K` | 8 | `expert_used_count` |
| Expert width `N` | 512 | `expert_feed_forward_length` |
| Indexer | 4 query heads, 1 key head, width 128 | `attention.indexer.head_count`, `.key_length` |
| Sparse budget | 512 blocks of 4 tokens: `top_k` = 2,048 | `attention.indexer.top_k`, `attention.compress_ratios` |
| N-gram layer | layer 1 | `ple.layers` |
| N-gram sizes | 2 and 3, 8 hash heads each: 16 heads | `ple.ngram_size` = 3, `ple.heads_per_ngram` = 8 |
| N-gram row width | 128 | `embedding_length_per_layer_input` |
| N-gram convolution | 4 taps, dilation 3 | `ple.conv_kernel` = 4. The dilation equals `ple.ngram_size` |
| N-gram table | 160 M rows | rows of `per_layer_token_embd.weight` |
| Native context | 1,048,576 | `context_length` |
| RoPE base | 10,000,000 | `rope.freq_base` |
| Stop tokens | 248044, 248046 | tokenizer |
| N-gram end token | 248044 | `ple.eos_token_id` |

Weight counts that follow from the sizes:

| Part | Weights |
| --- | ---: |
| One routed expert (gate, up, down) | 3.15 M |
| All routed experts, 40 × 256 | 32.2 B |
| Trunk without routed experts | 1.80 B |
| Output head | 0.51 B |
| Token embedding | 0.51 B |
| N-gram table, 160 M × 128 | 20.5 B |
| Routed experts one token reads, 40 × 8 | 1.01 B |

The name counts the experts and the trunk. The n-gram table is the larger half of a file and is absent from the "35B".

## Tensors

Per layer, under `blk.<i>.`. Shapes are rows × columns.

| Tensor | Shape | Notes |
| --- | --- | --- |
| `hc_attn_norm.weight` | 4 × 2,048 | F32. The file stores `1 + w` |
| `hc_attn_down_inject.weight` | (256 + 4) × 8,192 | Down rows first, then the 4 injection rows. Some files store `hc_attn_down` and `hc_attn_inject` apart |
| `hc_attn_up.weight` | 8,192 × 256 | |
| `hc_ffn_norm`, `hc_ffn_down_inject`, `hc_ffn_up` | as above | The mix before the feed-forward block |
| Recurrent layer: `attn_qkv_gate.weight` | (8,192 + 4,096) × 2,048 | q, k, v rows, then the gate `z`. Some files store `attn_qkv` and `attn_gate` apart |
| `ssm_beta_alpha.weight` | (32 + 32) × 2,048 | Or `ssm_beta` and `ssm_alpha` |
| `ssm_conv1d.weight`, `ssm_a`, `ssm_dt.bias`, `ssm_norm.weight`, `ssm_out.weight` | as Qwen3.5, at these widths | `ssm_out` is 2,048 × 4,096 |
| Attention layer: `attn_q.weight` | 8,192 × 2,048 | Per head, 256 query rows then 256 gate rows |
| `attn_k.weight`, `attn_v.weight` | 512 × 2,048 | |
| `attn_q_norm.weight`, `attn_k_norm.weight` | 256 | F32 |
| `attn_output.weight` | 2,048 × 4,096 | |
| `indexer.q_proj.weight` | 512 × 2,048 | F32 or BF16 |
| `indexer.k_proj.weight` | 128 × 2,048 | F32 or BF16 |
| `indexer.q_norm.weight`, `indexer.k_norm.weight` | 128 | F32 |
| `ffn_gate_inp.weight` | 256 × 2,048 | Router, F32 |
| `ffn_gate_exps.weight`, `ffn_up_exps.weight` | 256 × 512 × 2,048 | Or the fused `ffn_gate_up_exps` |
| `ffn_down_exps.weight` | 256 × 2,048 × 512 | |
| `ffn_gate_shexp`, `ffn_up_shexp` | 512 × 2,048 | Shared expert |
| `ffn_down_shexp.weight` | 2,048 × 512 | |
| `ffn_gate_inp_shexp.weight` | 2,048 | F32 scalar gate of the shared expert |
| Layer 1 only: `ple_key.weight` | 8,192 × 2,048 | |
| `ple_value.weight` | 2,048 × 2,048 | |
| `ple_norm_key`, `ple_norm_query`, `ple_norm_conv` | 4 × 2,048 | F32 |
| `ple_conv1d.weight` | 8,192 × 4 | F32 taps per channel |

Outside the layers: `token_embd.weight` (V × H), `output.weight` (V × H, or tied to the embedding when absent), `output_hc_norm`, `output_hc_down`, `output_hc_up` (the final mix, without injection rows) and `per_layer_token_embd.weight` (160 M × 128).

An expert is one contiguous slab of its tensor, because the expert index is the outermost dimension. [The miss path](opportunities.md#2--a-cheaper-miss) depends on that.

## Forward pass

The residual is `S` streams of `H` values per row, held in FP32. It starts as four copies of the token embedding.

### Mix

A mix turns the streams `x[s]` into one block input and, where it injects, four injection weights.

```text
n[s]    = x[s] * rsqrt(mean(x[s]^2) + eps) * norm[s]                  per stream, eps = rms_eps
low     = silu(down · concat(n) / S)                                  256 values
gate    = up · low                                                    8,192 values
input   = (1/S) * sum_s n[s] * sigmoid(gate[s])                       2,048 values
w[s]    = 2 * sigmoid(inject[s] · concat(n) / S)                      4 values
```

After the block: `x[s] += w[s] * block_output` for every stream. The final mix before the head computes `input` only. The model has no output norm.

### Layer

```text
if layer == 1:  streams = ngram(streams)
(input, w) = mix(hc_attn);  streams += w ⊗ mixer(input)               recurrent or attention
(input, w) = mix(hc_ffn);   streams += w ⊗ moe(input)
```

### Recurrent mixer

The Gated DeltaNet of Qwen3.5 at 16 key heads and 32 value heads of width 128, with one numerical change: the output gate is `sigmoid(z)` where Qwen3.5 uses `silu(z)`.

### Attention

`attn_q` yields a query and a gate per head. Query and key take an RMS norm with a learned weight and then RoPE. Scale `1/sqrt(256)`. Each query head reads key/value head `h / 8`. The attention output of a head is multiplied by `sigmoid(gate)` before `attn_output`.

### Sparse selection

Tokens group into blocks of 4 by position. A block is complete once its fourth token exists.

- Each token projects a raw key with `indexer.k_proj`. A complete block's pooled key is the mean of its four raw keys, then RMS norm with `indexer.k_norm`, then RoPE at the position of the block's first token.
- Each query row projects four query heads with `indexer.q_proj`, RMS norm with `indexer.q_norm`, RoPE at its own position.
- Score of block `b` for a row: `sum over heads of relu(q_h · k_b) / sqrt(128)`, accumulated in FP32.
- While at most 512 blocks are complete, the row attends to everything before it. Past that, it attends to the 512 highest-scoring complete blocks and to the tokens after its last complete block.

State to keep per sequence and attention layer: the pooled key of every complete block (BF16, 256 bytes per block) and the raw keys of the up to 3 tokens of the open block.

**Tie rule, unverified.** `relu` makes a block score exactly zero when all four heads are negative. When fewer than 512 blocks score above zero, the choice among zero-score blocks decides the output. llama.cpp takes `ggml_top_k`, documented as unordered. Splash uses a radix select. Fidelity is counted against Splash, so the [kernel design](https://github.com/ddonofrio/lwie/issues/38) reads the tie behaviour of Splash's select and matches it.

### Feed-forward block

```text
scores   = ffn_gate_inp · input                                       256 values, FP32
top      = the 8 highest scores, lower expert index first among equals
weight_e = softmax over the 8 selected scores
routed   = sum_e weight_e * down_e · (silu(gate_e · input) * (up_e · input))
shared   = sigmoid(ffn_gate_inp_shexp · input) * down_sh · (silu(gate_sh · input) * (up_sh · input))
output   = routed + shared
```

### N-gram embedding

Runs once, before the mix of layer 1.

```text
ctx[0] = token, ctx[1] = token before, ctx[2] = token before that
        a position before the sequence start, or at or behind an end token, reads the end token
        and every older position of that window then reads the end token too
for n in (2, 3):
    mixed = xor over j < n of (ctx[j] * multiplier[j])                unsigned 64-bit
    for g in 0..8:  row[(n-2)*8 + g] = mixed mod head_size[head] + head_offset[head]
rows   = concat of the 16 table rows                                  2,048 values
key    = ple_key · rows                                               8,192 values
value  = ple_value · rows                                             2,048 values
k[s]   = rms_norm(key[s]) * ple_norm_key[s]
q[s]   = rms_norm(streams[s]) * ple_norm_query[s]
score  = (k[s] · q[s]) / sqrt(H)
g[s]   = sigmoid(sign(score) * sqrt(max(|score|, 1e-6)))
gated[s] = value * g[s]
c[s]   = rms_norm(gated[s]) * ple_norm_conv[s]
conv[s][t] = sum over tap k of taps[c][k] * c[s][t - (3 - k) * 3]      depthwise, causal
streams[s] += gated[s] + silu(conv[s])
```

`multiplier`, `head_size` and `head_offset` come from `ple.layer_multipliers`, `ple.head_vocab_sizes` and `ple.head_offsets`. Every product stays below 2⁶³, so unsigned arithmetic equals the reference's signed arithmetic. State to keep per sequence: the last 9 rows of `c`, BF16, 8,192 values each.

### Prediction block

The model ships one extra block for multi-token prediction. **Source: llama.cpp only.** Splash loads none of it and drafts with a separate DFlash2 model.

```text
e      = rms_norm(embedding(next token)) * enorm                      repeated over the 4 streams
h      = rms_norm(trunk streams before the final mix, as one 8,192 vector) * hnorm
x[s]   = eh_proj · concat(e, h[s])                                    4,096 → 2,048 per stream
x      = one attention layer with its own sparse selection, mixes and expert block
logits = output · mix(nextn.hc_head)(x)
```

The next draft step reads this block's output streams as its `h`. The block has its own key/value cache and block index. ggml-org publishes it as a separate `mtp-*.gguf` beside each quantization. Whether the Unsloth file contains it is part of the header check.

[splash]: https://github.com/incoai/splash/tree/4250b8664936b2cfb21d556bea517c9dfe1961a8
[q4h]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/Qwen4Exp.hpp
[q4c]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/Qwen4Exp.cpp
[q4t]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/Qwen4ExpTarget.cpp
[q4s]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/Qwen4Steps.cpp
[gguf]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/GgufImage.cpp
[hck]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels/shared/hyper_connection.metal
[ngk]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels/shared/ngram_embedding.metal
[bik]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels/shared/block_indexer.metal
[moe]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/ops/MoE.hpp
[llama]: https://github.com/ggml-org/llama.cpp/tree/fb681a34c587db77a4b64006448270ae4df033ff
[lq4]: https://github.com/ggml-org/llama.cpp/blob/fb681a34c587db77a4b64006448270ae4df033ff/src/models/qwen4exp.cpp
