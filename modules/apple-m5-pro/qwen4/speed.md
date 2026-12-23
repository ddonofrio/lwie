# Qwen4-35B-A3B · how to beat Splash on this device

[Back to the Qwen4 design](README.md)

The goal is a higher generation rate than Splash 1.9.1 on the same Mac mini, the same GGUF and the same requests, with outputs that pass the [agreed contract](README.md#decisions-for-the-maintainer). This note gives the cost model, the baseline protocol and one hypothesis record per lever. **Nothing here was measured.** Each record follows the [research method](../../research.md).

## What Splash publishes

| Fact | Source |
| --- | --- |
| Qwen4-35B-A3B `UD-Q4_K_M` on a 24 GB Mac: "has not been measured" | [performance][perf] |
| 16 GB M4, `UD-Q2_K_XL`, 14% of experts held: 17 to 18 tokens/s | [performance][perf] |
| Predecessor Qwen3.6-35B-A3B `UD-Q4_K_M`, all resident, M5 Pro 20-core: 175 tokens/s, llama.cpp 69 | [performance][perf] |
| Each further GiB of expert store on a 24 GB Mac: decode 11% to 23% faster | [server][ple] |
| Same first-ranked token as llama.cpp on the predecessor: 97.8% to 98.1% | [performance][perf] |

So no published number exists for this model on this class of device. **The baseline has to be measured here.**

## Cost model

A plain decode step reads, at 4.5 bits a weight:

| Part | Bytes |
| --- | ---: |
| Trunk without routed experts | 1.01 GB |
| 320 routed experts | 0.57 GB |
| Output head, all rows | 0.29 GB |
| Total | 1.87 GB |

The Qwen3.5 module moves about 250 GB/s in single-row decode ([baseline](../../splash/baseline.md)). At that rate a fully resident step takes about 7.5 ms: **about 130 plain tokens/s as the bandwidth bound, before speculation.** Three costs sit on top.

- **Misses.** An absent expert costs one read of about 2 MB, about 0.3 ms plus the round trip to the host. With miss probability `m` per expert use, a layer waits with probability `1 − (1 − m)^8`. At `m` = 2% a token waits in about 6 layers, about 2 to 3 ms. At `m` = 10% it waits in 23 layers and the step roughly doubles.
- **Dispatches.** A layer has two mixes of four small operations, a mixer, a router, the expert passes and a combine: about 560 dispatches a token. Splash reports 1 to 5 µs for each mix operation at decode. Fusing matters here in a way it did not for the 32-layer dense model.
- **Head.** 0.29 GB of 1.87 GB is the output head. LWIE's exact vocabulary selection reads a fraction of it. Splash reads all of it for the target.

## Baseline

Requested from the device owner. Run when the Mac is free.

| Field | Content |
| --- | --- |
| ID | QWEN4-02 |
| Device state | Mac mini M5 Pro, 24 GiB, on mains power, other heavy work stopped. Record `recommendedMaxWorkingSetSize`, free memory and memory pressure |
| Engine | Splash 1.9.1 as installed, default settings. Record the version and the full command |
| Model | The `Qwen4-35B-A3B` GGUF already on the device. Record its path, size and header SHA-256 |
| Requests | The frozen 10K coding prompt of the [v0.0.1 study](../../../benchmarks/results/omnicoder-m5-pro-v2/method.md) re-tokenized for this model, greedy, 1,024 output tokens. Then the same at a 2K prompt |
| Rounds | One warm-up, then 4 measured visits per prompt, first use and after reset apart |
| Metrics | Prompt time, time to first token, generation rate over `N − 1` intervals, request time, peak memory |
| Splash counters | From `/status` after each visit: `streamed_experts` (`cap_bytes`, `floor_bytes`, resident experts, hit rate, bytes read, `host_steps`), `streamed_table`, and the speculation counts |
| Also | One visit with `--verify-rows 1` or the equivalent setting that turns drafting off, to separate plain decode from speculation |

The counters matter as much as the rate. They say how many experts Splash holds here and what a miss costs it, which sets the size of every lever below.

## Levers

Ranked by expected gain. Each one is its own journal entry.

### QWEN4-03 · How many experts must stay resident?

| Field | Content |
| --- | --- |
| Observation | A token uses 8 of 256 routed experts per layer. The budget holds 72% to 100% of them |
| Mechanism | Expert use is skewed. A store holding the most used experts serves nearly every use. Competing explanation: code generation spreads uses evenly, and misses then scale with the absent share |
| Prediction | At a store of 85% of experts, under 2% of expert uses miss after warm-up |
| Invariants | None. Offline analysis |
| Falsifier | More than 10% of uses miss at 85% |
| Measurement | Record the 8 selected experts per layer and token from llama.cpp on the frozen prompts: 10K prompt plus 1,024 outputs, code and prose. Simulate LRU, ARC and static frequency at store sizes from 60% to 100% in steps of 5%. Simulate the three read-ahead predictors of the [memory plan](memory.md#read-ahead) and report recall and wasted reads |
| Decision | Analysis. First work on the device after the baseline. Its result sets the store policy and whether read-ahead is worth building |

### QWEN4-04 · Direct reads into file-layout slots

| Field | Content |
| --- | --- |
| Observation | Splash stages a missed expert and repacks it on the GPU |
| Mechanism | A slot in file layout takes the read directly. One read, no copy, no repack dispatch |
| Prediction | A miss costs at most the read time plus 50 µs. Resident decode of an expert in file layout stays within 3% of a reordered layout |
| Invariants | Output bits equal to a fully resident run |
| Falsifier | Register decode of the stored blocks costs more than 3% of an expert pass, or `F_NOCACHE` reads into Metal-wrapped memory are slower than staged reads |
| Measurement | Kernel benchmark of one expert pass in both layouts at 1, 4 and 8 rows. Read benchmark of 1,000 random experts with 4, 8 and 16 readers |
| Decision | Analysis. Prototype in [work package 5](work.md#wp5--expert-store) |

### QWEN4-05 · Draft with the prediction block

| Field | Content |
| --- | --- |
| Observation | Splash drafts with a separate DFlash2 model and loads none of the model's prediction block. The block is one layer |
| Mechanism | A draft token costs one layer and a reduced head, about 3% of a trunk step, and no extra model in memory. The memory goes to experts. Competing explanation: the DFlash2 draft accepts so many more tokens per pass that it wins despite its cost |
| Prediction | Accepted tokens per trunk pass of at least 2.0 on the coding prompt, and a generation rate at least 1.8 times plain |
| Invariants | Output equal to plain steps under the agreed contract. Rejected proposals leave no state: recurrent state, n-gram history, open block keys and expert counts |
| Falsifier | Fewer than 1.5 accepted tokens per pass at the best draft depth |
| Measurement | Acceptance by draft depth 1 to 6 on the frozen prompts, from the scalar reference or llama.cpp `draft-mtp`. Then the device A/B against plain |
| Decision | Analysis. A wrong proposal also routes experts. Verify width follows measured acceptance, as the Qwen3.5 adaptive loop does, with the miss cost added to the pass cost |

### QWEN4-06 · Fused mixes

| Field | Content |
| --- | --- |
| Observation | Two mixes a layer, each a norm, two small products and a gated mean: 81 mixes a token |
| Mechanism | One kernel per mix that folds the previous block's combine into the norm, the `silu` into the down product and the gated mean into the up product. Splash does the first two |
| Prediction | A mix costs under 8 µs at one row. Total mix time under 0.7 ms a token |
| Invariants | Bits equal to the unfused scalar order. The reduction order of each sum is fixed and documented |
| Falsifier | The fused kernel is slower than three dispatches at 1 and 8 rows |
| Measurement | Kernel benchmark with 2 µs noise budget |
| Decision | Analysis. [Work package 4](work.md#wp4--kernels) |

### QWEN4-07 · Exact vocabulary selection on a 4-bit head

Carries the open question of the [Splash study](../../splash/qwen4.md#vocabulary-selection): bound each row from its block scales and score only rows that can still win. Test the bound offline on recorded final hidden states before writing a kernel. Prediction: at most 10% of rows scored in greedy mode. Falsifier: more than 50%.

## Order of attack

1. Baseline QWEN4-02 and trace QWEN4-03. They need the device and no LWIE code beyond a trace tool.
2. Correctness path: binder, scalar reference, kernels. No speed claim until outputs pass.
3. Store with direct reads, then read-ahead if the trace supports it.
4. Speculation with the prediction block.
5. Head selection, fused mixes, prompt path.

Speculation and the store interact. Test each alone and then together, as the research method requires.

[perf]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/performance.md
[ple]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/server.md#ple-table-streaming
