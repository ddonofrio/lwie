# Qwen4-35B-A3B · memory plan and expert store

[Back to the Qwen4 design](README.md)

The device has 24 GiB. The recommended file, Unsloth `UD-Q4_K_M`, is 35.2 GB. This note says what stays in memory, what stays on the SSD and how the two meet. **Every figure is an estimate from tensor shapes and published file sizes.** [Work package 1](work.md#wp1--binder-and-header-fixture) replaces the estimates with the tensor directory of the real file.

## Where the bytes are

| Part | Estimate | Placement |
| --- | ---: | --- |
| N-gram table, IQ4_NL, 72 bytes a row | 11.5 GB | SSD. A token reads 16 rows |
| Routed experts, 10,240 of them | 18.1 GB at 4.5 bits, up to about 21.7 GB from the file size | Store in memory for most, SSD for the rest |
| Trunk without routed experts | 1.0 to 1.3 GB | Memory |
| Output head and token embedding | 0.3 GB each, one copy when tied | Memory |
| Key/value cache, FP16, 10 layers | 21.1 kB a token: 0.68 GB at 32K, 2.2 GB at 104K | Memory |
| Residual, scratch, recurrent state | about 0.5 GB | Memory |

The range for the experts matters. At 4.5 bits an expert is 1.77 MB. The published file size leaves about 21.7 GB after the table and an estimated trunk, which would mean about 5.4 bits and 2.1 MB an expert.

## Budget

Splash sizes its Metal budget from the GPU's recommended working set and reports that Macs of 16 to 128 GB leave 12% to 32% unwired at the default limit ([memory and context][mem]). On 24 GiB that puts the budget between about 17.5 and 21 GiB.

| Case | Budget | Fixed parts at 32K context | Expert store | Share of experts resident |
| --- | ---: | ---: | ---: | ---: |
| Low | 18.8 GB | 3.2 GB | 15.6 GB | 72% to 86% |
| High | 22.5 GB | 3.2 GB | 19.3 GB | 89% to 100% |

The device sits in a regime where most experts fit and the remainder decides the speed. Splash measured on a 24 GB Mac that each further GiB of expert store raises decode by 11% to 23% ([table streaming][ple]). **Memory spent on anything other than experts is the first cost to remove.** That one fact drives the choices below.

| Choice | Bytes returned to experts | Output effect |
| --- | ---: | --- |
| Draft with the model's own prediction block, no separate draft model | about 1 GB. Splash's draft and projector add 1.8 GB to its download | None |
| Text only, no vision projector | part of the above | None |
| One copy of a tied head and embedding | 0.3 GB when tied | None |
| Stream the n-gram table with a small row cache | 11.5 GB | None |
| Context capacity as a load setting, default 32,768 | 1.5 GB against 104K | None. A longer context is a load option |
| 4-bit key/value cache in the trained NVFP4 format | 0.48 GB at 32K | **Changes scores.** llama.cpp stores FP16. Needs [approval](README.md#decisions-for-the-maintainer) |

**Measure first.** `recommendedMaxWorkingSetSize` on the device fixes the budget row. It is one Metal property read, part of [the baseline](speed.md#baseline).

## Expert store

### Layout

An expert is one slot. A slot holds the expert's three tensors exactly as the file stores them, each page-aligned inside the slot. Kernels decode the GGUF blocks in registers.

Splash reads a missed expert into a staging buffer and a repack kernel rewrites it into the slot ([streamed experts][streamed]). Keeping the file layout removes that dispatch and that copy: **a miss is one direct read into the place the kernel reads from.** The cost is a decode kernel per stored format and the extra bytes of page alignment, at most 3 × 16 KiB a slot, under 3%. The [weight-layout verdict](../../splash/weight-layout.md) already found that reordering changes the bytes read by zero.

- Slots of one format mix share a size. Formats differ across layers in a `UD` file, so the store keeps one pool per slot size.
- Pools are plain page-aligned allocations wrapped as Metal buffers without a copy. `F_NOCACHE` reads need the alignment and keep the page cache from holding a second copy.
- A slot table per layer maps expert index to slot address or to "absent". Kernels reach experts through it, so resident and streamed experts run the same kernels.

### Residency

- **Pinned set.** The shared experts and the routed experts of the prediction block's hot set stay resident.
- **Replacement.** Start with a frequency-and-recency policy chosen by [the trace simulation](speed.md#qwen4-03--how-many-experts-must-stay-resident). ARC is the candidate Splash uses. The simulation compares it with a static frequency ranking and with LRU on the same trace before any policy is coded.
- **Warm start.** Save the per-expert use counts at unload. Load the highest-count experts first, so a fresh process starts with the last session's hot set.

### A decode step with misses

1. The router of layer `l` selects experts for every row of the step.
2. Resident experts and the shared expert run at once.
3. Each absent expert is read by a pool of reader threads straight into a claimed slot. The GPU stays awake during the read.
4. The remaining experts run, and the combine adds all contributions in a fixed order, so the output bits equal a fully resident run.

### Read-ahead

While layer `l` computes, predict the experts of layer `l + 1` and start their reads. Candidate predictors, ranked by the trace simulation before any is coded:

| Predictor | Cost | Source |
| --- | --- | --- |
| Router of `l + 1` applied to the input of `l` | One 256 × 2,048 product | Splash |
| The experts the previous token used at `l + 1` | None | New |
| Both, union capped at a read budget | As above | New |

A wrong prediction costs one read and may evict a useful expert. A read-ahead therefore fills a slot only from the cold end of the replacement order.

### Prompt processing

A block of 2,048 prompt rows routes nearly every expert of a layer. Running it through the store would evict the decode set and read up to the whole absent share once per block.

- Process a prompt **layer-major over a group of blocks**: all rows of the group pass layer `l` before layer `l + 1`, so each absent expert is read once per group.
- Absent experts of a prompt pass through a **bypass ring** of transient slots. They enter the store only by the ordinary replacement order after the prompt, from the counts the prompt recorded.
- The residual costs 32 kB a row in FP32. A group of four blocks holds 268 MB.

With 15% of experts absent, a group reads about 2.7 to 3.3 GB, about 0.4 s on this SSD. **Estimate.**

## N-gram rows

A token needs 16 rows of 72 bytes at positions that depend only on the last three tokens.

- **Prompt.** All row positions are known when the request arrives. Read them in sorted order with the reader pool, one block of rows ahead of the GPU.
- **Decode.** The rows of a verified position are known when the draft proposes it, before the trunk starts. Read them during the draft. A plain step reads them while layer 0 runs.
- **Cache.** A small host cache keyed by row id. Splash found no gain past 256 MiB. Start at 64 MiB and size it from the measured hit rate.

A row is read with one uncached read of the 4 KiB page that holds it, or two when it straddles a boundary.

## Key/value cache and sparse attention

Past 2,048 tokens a query reads 512 blocks plus its open block, whatever the context length. The block index costs 256 bytes a block and layer: 6.4 MB a layer at 100K tokens. Long-context decode therefore costs almost the same as short-context decode, and the cache is a capacity cost only.

Keep FP16 by default, as llama.cpp does. The 4-bit format is a separate, approved experiment. Moving cold key/value pages to the SSD is a later option for contexts past the budget. The block index stays in memory in that case, because selection reads all of it.

[mem]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/server.md#memory-and-context
[ple]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/server.md#ple-table-streaming
[streamed]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/server.md#streamed-experts
