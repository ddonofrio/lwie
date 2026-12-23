# Qwen4-35B-A3B · where the advantage is

[Back to the Qwen4 design](README.md)

Splash is a general engine for Apple silicon from 16 to 128 GB. LWIE runs one model on one machine: an M5 Pro with a 15-core CPU, a 16-core GPU and 24 GiB of shared memory. This note walks one request through that machine in bytes and milliseconds and ranks the places where knowing the exact machine and the exact settings can pay. **Every figure is an estimate on paper**, from tensor shapes, file sizes and the [recorded launch](baseline.md#reference-configuration). Each place to look names the measurement that prices it and the design task that owns it.

## The request on this machine

The maintainer's use is a chat with reasoning high: a short or shared prompt, then a long generation. Generation dominates the request. Time to the first token matters when the prompt is long.

```text
arrival → n-gram rows + prompt blocks → first token → [ draft 7 → verify rows → accept k ] repeated → last token
                                                         │            │
                                                         │            └ per row and layer: 8 of 256 experts, in memory or on the SSD
                                                         └ separate 790 MB model on the same GPU
```

At 105 tokens/s **one delivered token has 9.5 ms.**

## Where the bytes are

| Part | Bytes | Where it lives in the launch |
| --- | ---: | --- |
| N-gram table | 11.5 GB | SSD. A token reads 16 rows of 72 bytes |
| Routed experts, 10,240 | about 18 to 19 GB, 1.7 to 1.85 MB each | 6,614 in memory, about 11.2 to 12.2 GB. 3,626 on the SSD, about 6.2 to 6.7 GB |
| Trunk without routed experts | about 1 GB | Memory |
| Token embedding and output head | 0.3 to 0.5 GB each | Memory |
| Key/value cache, int8, 131,072 positions | 1.36 GB: 10 layers × 1,040 bytes a token | Memory, reserved in full |
| Block index for sparse attention | about 0.08 GB at full capacity | Memory |
| Draft model | 0.79 GB | Memory |
| Image projector | size to read from its file | Memory |

Add the parts in memory: about 16 to 17 GB of the 24 GiB. **About 7 GiB of this machine hold no part of the model during the launch.** The split between what macOS needs and what a general budget rule leaves unused is the first thing to measure.

## What one token moves

| Per plain step | Bytes |
| --- | ---: |
| Trunk without routed experts | about 1.0 GB |
| 320 expert uses: 8 experts in each of 40 layers | about 0.57 GB |
| Output head, every row | about 0.27 GB |
| Total | about 1.9 GB |

LWIE's Qwen3.5 decode moves about 250 GB/s on this device, which states 307 GB/s ([baseline of the Splash study](../../splash/baseline.md)). At that rate a plain step with every expert in memory takes about 7.6 ms: **about 130 tokens/s with no speculation at all.** Splash delivers 105 with a draft. Its 9.5 ms a token therefore hold more than memory traffic, and three facts of this model explain where it can go.

**Misses.** 36% of the experts are on the SSD. If expert use were even, a token would miss 115 of its 320 uses and read about 200 MB, more than 30 ms at 6 GB/s. The launch runs three times faster than that bound allows, so use is skewed and the 64% in memory serve nearly every use. The arithmetic also gives the price: **each 1% of uses that miss is about 3 experts, 5.7 MB and about 1 ms a token, a tenth of the token's time.** The miss rate is the most sensitive number of the whole design.

**Verify rows do not share experts.** In a dense model a verify pass of 8 rows reads each weight once for all rows. Here the dense trunk and the head are shared, and each row routes its own 8 experts a layer. A pass of 8 rows can read up to 4.6 GB of experts where a plain step reads 0.57 GB, and every expert a rejected row chose is traffic, a possible miss and a possible eviction for nothing. Rows that choose the same expert can share its read.

**Small operations.** A layer runs two mixes of four small operations, a mixer, a router, the expert passes and a combine: about 560 dispatches a step. At 2 to 5 µs each that is 1 to 3 ms, between a tenth and a third of the token.

The recorded launch gives one more clue. Splash reaches 167 tokens/s with reasoning off, 32K capacity, images off and temperature 0, and about 105 as launched. **The serving settings cost it about 60 tokens/s.** The candidates are fewer experts in memory, because capacity, draft and projector take their bytes, and fewer accepted proposals under sampling at temperature 1.0. The [baseline counters](baseline.md#baseline-protocol) separate the two.

## Places to look

Ranked by expected gain on paper. The ranking is a forecast. The baseline counters set the real order.

### 1 · More experts in memory

Splash's own figure is 11% to 23% more decode for each further GiB of expert store on a 24 GB Mac ([table streaming][ple]). One GiB holds about 600 experts, 6% of all.

| Source of bytes | Bytes | What this machine allows |
| --- | ---: | --- |
| The 7 GiB outside the model | to measure | A fixed byte map for this one Mac mini in place of a rule for every Mac: measure what macOS and the usual applications need here, and set the wired limit to match |
| Key/value reserve | up to 1.36 GB | A reply after a short prompt uses a few percent of 131,072 positions. Lend the unused pages to experts and take them back as the context grows |
| Draft and projector | 0.79 GB and the projector | Hold each only while a request uses it, or draft with the model's own block. [Open with the maintainer](README.md#open-with-the-maintainer) |
| Expert codes | about 10% of the store, to verify | The 4-bit codes are unevenly used. A lossless packing that the kernel expands in registers holds more experts in the same bytes |

Design task: byte map of the 24 GiB. Journal QWEN4-08.

### 2 · A cheaper miss

An expert is three tensors in three places of the file. Splash reads a missed expert into a staging buffer and a GPU kernel repacks it into its slot.

- **One extent per expert.** LWIE arranges weights for the GPU at load. For this model the arrangement lives on the SSD: a layout file written once from the GGUF, with each expert as one page-aligned extent in the order the kernel reads. A miss is one direct read into the slot. Cost: about 19 GB of disk and one pass at first load.
- **Neighbors that fire together.** Experts chosen together sit side by side in the layout file, so one read serves several misses. The order comes from a router trace.
- **Idle cores.** The GPU works and most of the 15 CPU cores wait. They issue reads ahead of the layer that needs them, from the previous token's choices and from the next layer's router.
- **Residency by evidence.** The policy that keeps the right 64% is chosen by simulation on a recorded trace before any is coded. Counts persist across loads, so a fresh process starts with the last session's set.

Design task: expert miss path and on-disk layout. Journal QWEN4-03 and QWEN4-04.

### 3 · Speculation that knows it is a mixture of experts

- **Price a row in bytes.** The number of rows to verify follows the expected accepted tokens per byte moved, with each row's expert reads and expected misses in the cost.
- **Group rows by expert.** Within a layer, run each chosen expert once over all the rows that chose it.
- **Rejected rows leave no trace.** They do not move the residency counts and do not evict.
- **Draft beside the GPU.** The draft is a 790 MB model that shares the GPU with the trunk. On this chip the CPU cores and their matrix units are idle during a verify pass. Running the draft there lets it prepare the next block while the GPU verifies the current one.
- **Acceptance under sampling.** At temperature 1.0 the rule that accepts a proposal decides how many survive. The design states the rule, its effect on the output distribution and on the [fidelity count](baseline.md#fidelity-contract).

Design task: speculation loop. Journal QWEN4-05. The draft question stays open in it.

### 4 · The token path

- **Fused mixes.** One kernel per mix that folds the previous block's combine into the norm and the gated mean into the up product. 81 mixes a token.
- **Experts in their stored format.** The kernel expands `IQ4_XS` blocks in registers from the layout the store holds, so memory holds no second form.
- **Sparse attention on int8.** Past 2,048 tokens a query reads 512 selected blocks of 4 tokens, whatever the context length. The kernel reads the int8 pages of the launch format directly.
- **Dispatch budget.** A target count of submissions and dispatches a step, set from the 560 of the plain schedule.

Design task: token-path kernels. Journal QWEN4-06.

### 5 · The output head

The launch samples from the 20 best tokens. LWIE's Qwen3.5 module finds the winners exactly from high bits and error bounds and scores only the rows that can still qualify. The head is about a seventh of a plain step's bytes, and every verified row needs it. The task carries the bound to a 4-bit head and to an exact top 20.

Design task: exact top-k selection. Journal QWEN4-07.

### 6 · Time to the first token

- **Prompt blocks with experts on the SSD.** A block of 2,048 rows routes nearly every expert of a layer. Processing a group of blocks layer by layer reads each absent expert once per group, through transient slots that leave the decode set in place.
- **N-gram rows.** All 16 rows of every prompt position are known at arrival. Read them sorted, ahead of the GPU.
- **State reuse.** A chat repeats its prefix. The recurrent state, the key/value pages and the n-gram history of a shared prefix are kept and resumed, as [issue 30](https://github.com/ddonofrio/lwie/issues/30) does for Qwen3.5.
- **Images.** The projector path, [open with the maintainer](README.md#open-with-the-maintainer).

Design task: prompt path, state reuse and images. Journal QWEN4-09.

## What each task needs from the device

The design tasks work on paper and name their measurements. These three device facts feed all of them and are recorded once, when the device is free.

1. **Header of the model file**: metadata and tensor directory, a few seconds of reading. It replaces every byte estimate above, names the stored format of each tensor and says whether the prediction block is in the file.
2. **The Splash baseline** with its counters, [as specified](baseline.md#baseline-protocol).
3. **Machine constants**: the GPU's recommended working set, free memory with the usual applications open, and the SSD's read rate for 2 MB reads at 1, 8 and 32 readers.

[ple]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/server.md#ple-table-streaming
