# Qwen4-35B-A3B · work packages

[Back to the Qwen4 design](README.md)

Each package is one reviewable change with its own failing test first, as the [project workflow](../../../DEVELOPMENT.md) requires. The [architecture reference](architecture.md) is the specification. Packages 1 to 3 need no Metal. **No package starts before the maintainer decides the [open points](README.md#decisions-for-the-maintainer).**

```text
WP1 binder ──► WP2 scalar reference ──► WP4 kernels ──► WP6 decode ──► WP8 speculation ──► WP10 module
      │               │                      │              ▲                                  ▲
      └──► WP3 trace tool          WP5 expert store ───────┘            WP7 prompt path ───────┤
                                   WP9 n-gram rows ────────┘                                   │
```

The crate lives at `modules/apple-m5-pro/qwen4/compute` with a `plugin` beside it, as Qwen3.5 does. Four threads are changing the Qwen3.5 crate now. **Copy what Qwen4 needs from Qwen3.5 at a named revision and share nothing until those changes land.** Extraction of a shared crate is its own later change under the [extraction rule](../../DEVELOPMENT.md#required-evidence).

## WP1 · Binder and header fixture

- **Build.** A GGUF reader for `qwen4exp`: metadata keys and tensor directory of the [reference tables](architecture.md#sizes). Accept the fused and the split forms of `hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha` and `ffn_gate_up_exps`. Report each mismatch with the tensor name and the expected shape.
- **Build.** A header dump tool: every key, every tensor name, type, shape, offset and byte size, as text. Run it on the device file. Commit the dump of the metadata and a per-type byte summary as the fixture. Keep the weights out of the repository.
- **Test first.** A synthetic header with the 40-layer directory binds. A header with one renamed tensor, one wrong shape and a missing `ple.` key each fail with the specific requirement.
- **Closes.** The open check of the architecture reference, the byte estimates of the [memory plan](memory.md#where-the-bytes-are), which quantization types the kernels must decode, whether the head is tied, and whether the prediction block is in the file.

## WP2 · Scalar reference

- **Build.** A CPU forward pass in plain Rust, single-threaded FP32 accumulation in a fixed order: mixes, recurrent mixer, attention with sparse selection, routed and shared experts, n-gram embedding, final mix, head. Decoders for every GGUF type WP1 found. The llama.cpp tables are MIT: keep the notice.
- **Build.** The prediction block, when WP1 finds it.
- **Test first.** Per operation, a hand-computed fixture at tiny sizes: one mix at `S` = 4, `H` = 8, `R` = 2. One n-gram hash against the published multipliers. Sparse selection with 600 blocks including a tie at zero.
- **Acceptance.** On the device file: logits of a 64-token prompt against llama.cpp at `fb681a34` on CPU, same first-ranked token at every position and maximum logit difference within the agreed tolerance. Then 4,096 positions for the agreement statistic.
- **Risk.** Speed. A CPU pass over 1.9 GB of 4-bit weights a token runs near one token a second. The reference reads experts through `mmap` and needs the device.

## WP3 · Router trace tool

- **Build.** A llama.cpp evaluation callback that writes the 8 selected expert indices per layer and token, and the final hidden row per token. A simulator for store policies and read-ahead predictors over a trace.
- **Test first.** The simulator on a synthetic trace with a known hit rate for LRU.
- **Acceptance.** The record of [QWEN4-03](speed.md#qwen4-03--how-many-experts-must-stay-resident) filled in with device data, and the offline bound test of QWEN4-07.

## WP4 · Kernels

Each kernel is checked against WP2 at boundaries, across alignments and after repeated calls.

| Kernel | Notes |
| --- | --- |
| Mix | Fused norm, down, up and gated mean. Variant that folds the previous combine. FP32 streams |
| 4-bit projections | Register decode of each stored type at 1 to 16 rows. Reuse the Qwen3.5 dispatch shape for the recurrent and attention projections |
| Recurrent mixer | The Qwen3.5 kernels at 16 and 32 heads with the sigmoid gate |
| Attention | Gated heads over a block list. Dense below 2,048 tokens |
| Indexer | Project, pool, score, select. Exact top-512 with the tie rule of WP2 |
| Router | FP32 scores, top 8, softmax, lower index first among equals |
| Experts | All experts of a layer in one dispatch through the slot table, file layout |
| N-gram | Gate and dilated convolution over the staged rows |

## WP5 · Expert store

- **Build.** Pools, slot tables, the reader pool with `F_NOCACHE`, the replacement policy WP3 selected, warm start, the bypass ring for prompts. Counters: uses, hits, reads, bytes, read latency, evictions.
- **Test first.** A file of synthetic experts and a store of half their size: every routed expert returns its own bytes under random routing, eviction and concurrent read-ahead.
- **Acceptance.** [QWEN4-04](speed.md#qwen4-04--direct-reads-into-file-layout-slots) measured. Output bits equal to a run with every expert resident, at store sizes of 100%, 85% and the minimum.

## WP6 · Decode loop

- **Build.** One command buffer per token: embedding, n-gram rows, 40 layers, final mix, head. State: recurrent state, key/value pages, block index, open block keys, n-gram history. Reset and repeated requests.
- **Acceptance.** Token IDs equal to WP2 on the frozen prompts. Plain generation rate measured against the Splash visit without drafting.

## WP7 · Prompt path

- **Build.** Layer-major groups of blocks, experts grouped by rows, the bypass ring, n-gram rows read in sorted order, block index written as blocks complete.
- **Acceptance.** State after a prompt equals the state after the same tokens through WP6 within the agreed tolerance. Prompt time against the baseline at 2K and 10K.

## WP8 · Speculation

- **Build.** The proposer on the prediction block with its own key/value cache and block index. Tree or chain verification through the trunk. Commit of the accepted path only: recurrent state, n-gram history, block keys, expert counts. The adaptive width of the Qwen3.5 loop with the miss cost in the pass cost.
- **Acceptance.** [QWEN4-05](speed.md#qwen4-05--draft-with-the-prediction-block) measured. Outputs equal to WP6 under the agreed contract for greedy and seeded sampling.

## WP9 · N-gram rows

- **Build.** The row reader, the host cache, read-ahead for prompts and for proposals.
- **Test first.** A synthetic table: every row returns its own bytes, including rows that straddle a page.
- **Acceptance.** No step waits for rows after warm-up on the frozen prompts. Report the wait histogram.

## WP10 · Module, profile and acceptance

- **Build.** The plugin, a [model profile](../../../docs/architecture/selection.md) for Qwen4-35B-A3B with the published sampler settings, automatic selection of the verified defaults, diagnostics for unsupported files.
- **Acceptance.** The six kinds of [required evidence](../../DEVELOPMENT.md#required-evidence) through the public SDK, and the comparison with the Splash baseline on the same requests.
