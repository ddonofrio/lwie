# SPLASH-05 · Qwen4 on 24 GiB

[Back to the Splash study](README.md)

**Verdict: postpone to a Qwen4 module.** Qwen3.5-9B is dense and fits in memory, so keeping experts on the SSD has nothing to act on there. Qwen4-35B-A3B needs it: its smallest useful files are larger than the device's memory. This note records the architecture and the storage design so a `modules/apple-m5-pro/qwen4/` module can start from it.

**Superseded in part.** The [Qwen4 design](../apple-m5-pro/qwen4/README.md) checks the architecture against Splash and llama.cpp and corrects two statements below: the routed experts take 18 GB or more, and the prediction module is one extra block that Splash leaves unused.

Everything here comes from Splash's reader ([`Qwen4Exp.hpp`][q4]) and documentation. **Nothing was run.** Verify each shape against the GGUF metadata before writing a binder.

## Architecture

GGUF architecture name `qwen4exp`. Native context 1,048,576.

| Part | Shape |
| --- | --- |
| Trunk | 40 layers, hidden width 2,048 |
| Attention | 16 query heads, 2 key/value heads, head width 256 |
| Recurrent mixer | Gated DeltaNet with 16 key heads and 32 value heads of width 128 |
| Feed-forward | Mixture of experts: 256 experts, 8 routed per token plus one shared expert, intermediate width 512 |
| Residual path | Hyper-connections: 4 residual streams mixed by rank-256 maps. They take the place of every normalization ([`HyperConnection.h`][hyper]) |
| Sparse attention | An indexer with 4 heads of width 128 scores blocks of 4 tokens and keeps the top 512 blocks ([internals][sparse]) |
| N-gram embedding | At layer 1, a table lookup for 2-grams and 3-grams, 8 hash heads each, 160 M rows of width 128. 16 rows per position ([`NgramEmbedding.h`][ngram]) |
| K/V | Trained for a 4-bit cache format, 576 bytes per token and layer |
| Prediction | A built-in multi-token prediction module of about 2 B parameters |

Published files: Unsloth `UD-IQ4_XS` at 32.0 GB and `UD-Q4_K_M` at 35.2 GB. The n-gram table alone is 11.5 GB in IQ4_NL. The published sampler settings are temperature 1.0 for general use and 0.7 for code.

## Why it suits this engine

A token routes to 9 of 257 experts per layer. Each expert holds three 2,048 × 512 projections, about 3.1 M weights. The active feed-forward weights per token are about 40 × 9 × 3.1 M = 1.1 × 10⁹, against 4.8 × 10⁹ for Qwen3.5-9B. With attention, recurrent and hyper-connection weights at width 2,048, a token reads on the order of 1.5 GB at 4 bits where Qwen3.5-9B reads 7.9 GB. **Estimate.** On a bandwidth-bound decoder that suggests several times the plain token rate of the current module, before speculation.

## What Splash does to fit it

### Expert store

[`ExpertStore.hpp`][store] and [server, streamed experts][streamed]:

- Expert weights live in **slots** of one size. A floor of slots stays resident. Up to 48 elastic chunks of about 1 GiB grow and shrink with memory pressure.
- A slot is recycled by ARC, which balances recency and frequency.
- A miss reads the expert from the SSD with `F_NOCACHE` on 32 reader threads, so the page cache holds no second copy. A repack kernel writes the file bytes into the slot layout.
- **Read-ahead.** The router of the next block is evaluated early, and its predicted experts are requested before the block needs them.

### N-gram rows

[Server, PLE table streaming][ple]: the table stays on the SSD. A sparse row store fetches the 16 rows per position and keeps a host cache, 237 MiB at most by default. Prompt blocks batch their row reads.

## Hypothesis record

| Field | Content |
| --- | --- |
| ID | SPLASH-05 |
| Observation | The smallest Qwen4 files are 32 GB. The device has 24 GiB. A token uses 9 of 257 experts per layer. |
| Mechanism | Resident slots for frequent experts plus direct SSD reads for the rest keep the working set under memory. Competing explanation: code generation spreads over most experts, and misses then dominate token time. |
| Prediction | With 16 GB of slots, the miss rate after warm-up stays under 2% of expert uses on a code workload. An M5 Pro SSD reads about 6 GB/s, so a missed expert of about 1.6 MB at 4 bits costs about 0.3 ms plus queueing. |
| Invariants | Output equal to a fully resident run on a larger machine, or to llama.cpp at the same quantization within its own tolerance. |
| Falsifier | A recorded router trace shows more than 10% of uses outside the 16 GB most frequent experts. |
| Measurement | Record router choices from any correct runtime on a code workload. Simulate ARC at several slot counts offline. This needs no LWIE code and no Metal. |
| Decision | Analysis stage. Postponed until a Qwen4 module starts. The offline trace simulation is the first step. |

## Work breakdown for a Qwen4 module

In dependency order. Items 1 to 4 are CPU work with scalar references.

1. **Binder and formats.** Read `qwen4exp` metadata. Decode the 4-bit and 5-bit GGUF formats the chosen file uses (IQ4_XS, IQ4_NL, Q4_K, Q5_K, Q6_K for some tensors). LWIE decodes Q8_0 only today ([`q8.rs`](../apple-m5-pro/qwen3.5/compute/src/q8.rs)). The llama.cpp tables are MIT.
2. **Scalar forward reference.** Hyper-connection mixing, routed experts, sparse attention selection and the n-gram lookup, checked against llama.cpp logits. llama.cpp supports the architecture from its pull request 33626.
3. **Router trace and ARC simulation**, as in the record above.
4. **Expert store.** Slots, ARC, direct reads. The design transfers from Splash as described. The read-ahead needs the next block's router input, which is available one block early only approximately. Measure its hit rate.
5. **Kernels.** Expert products at 2,048 × 512 are small. Batch the 9 experts of a layer in one dispatch. Plane layouts are required for 4-bit formats, which is where [SPLASH-07](weight-layout.md) reopens.
6. **K/V in the trained 4-bit format**, where [SPLASH-03](kv-cache.md) reopens.
7. **Speculation.** The built-in prediction module fills the role of `blk.32` here. llama.cpp serves it with a draft depth of 2.

## Vocabulary selection

LWIE's [exact vocabulary selection](../apple-m5-pro/qwen3.5/compute/src/vocab_prune.rs) splits each Q8_0 head row into a high plane and a low plane. It scores the high plane, bounds what the low plane can add, and finishes only rows that can still win. Splash scores every row.

The technique carries to a 4-bit head with one change. A 4-bit code has no low plane to defer. Bound a row instead from its per-group scales: `|row · x| ≤ Σ_groups scale_g * max_code * ‖x_g‖₁`. Compute `‖x_g‖₁` once per token, take the bound over the scale plane alone, and score only rows whose bound exceeds the running best. For K-quant formats the scale plane is 6 bits per 16 or 32 weights, about 5% of the head. Whether the bound is tight enough to prune is **unverified**. Test it offline on recorded hidden states before writing a kernel.

[q4]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/Qwen4Exp.hpp
[store]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/ExpertStore.hpp
[hyper]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/abi/HyperConnection.h
[ngram]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/abi/NgramEmbedding.h
[sparse]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/internals.md#sparse-attention
[streamed]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/server.md#streamed-experts
[ple]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/server.md#ple-table-streaming
