# Qwen4-35B-A3B on Apple M5 Pro · design

**Status: design only. No code exists and nothing here was measured.** The goal is to run Qwen4-35B-A3B on the 24 GiB Mac mini faster than Splash 1.9.1 does on the same machine and file. This folder holds the research and the plan an implementer starts from. The [investigation journal](../../../.agents/investigations/README.md) tracks it as QWEN4-01.

| Note | Content |
| --- | --- |
| [Architecture reference](architecture.md) | Sizes, tensors and the forward pass, checked against Splash and llama.cpp |
| [Memory plan and expert store](memory.md) | What stays in memory, what stays on the SSD, and how a miss is served |
| [How to beat Splash](speed.md) | Cost model, baseline protocol and one hypothesis record per lever |
| [Work packages](work.md) | Ten changes in dependency order with tests and acceptance |

## Findings

1. **The architecture is settled.** Splash and llama.cpp implement the same model independently and agree on every formula in the reference. The published configuration and the GGUF header remain to be compared, because the study host cannot reach Hugging Face.
2. **There is no published number to beat.** Splash states that it has not measured this model's `UD-Q4_K_M` file on a 24 GB Mac. The baseline is a measurement on this device.
3. **Memory decides the speed here.** The file is 35.2 GB. The 11.5 GB n-gram table streams from the SSD at 16 small rows a token. Of the 18 to 22 GB of routed experts, 72% to 100% fit, depending on the device's Metal budget. Splash measured 11% to 23% more decode per extra GiB of experts on 24 GB.
4. **The plan's advantage over Splash is three things.** Spend no memory on a separate draft model and draft with the model's own prediction block, which Splash leaves unused. Read a missed expert straight into the place the kernel reads it, without Splash's staging and repack. Score only the vocabulary rows that can win, where Splash scores all of them.
5. **A fully resident step reads about 1.9 GB**, against 7.9 GB for Qwen3.5-9B. The bandwidth bound is about 130 plain tokens a second before speculation. **Estimate.**
6. **Long contexts cost little.** Past 2,048 tokens each query attends to 512 selected blocks of 4 tokens. The context length sets memory, and barely the time per token.

Two statements of the earlier [Splash study note](../../splash/qwen4.md) are corrected here. The routed experts need 18 GB or more at 4 bits, so "16 GB of slots" holds at most 86% of them. The prediction module is one extra block of the same shape as a trunk attention layer, and Splash does not use it.

## Decisions for the maintainer

1. **Output contract.** Splash agrees with llama.cpp on the first-ranked token at 97.8% to 98.1% of positions for the predecessor model, and llama.cpp's own CPU and Metal backends agree at 96.5% to 96.9%. Token-for-token equality with llama.cpp over 1,024 outputs is out of reach for a 4-bit mixture of experts. Proposal: the LWIE scalar reference is the exact control for every kernel and for speculation, and agreement with llama.cpp is reported as a statistic with a floor of 98% over 4,096 positions.
2. **Key/value format.** FP16 as llama.cpp stores it, or the 4-bit NVFP4 format the model was trained with. The 4-bit format returns about 0.5 GB to the experts at 32K and changes scores against the llama.cpp reference. Proposal: FP16 by default, NVFP4 as a later experiment with its own record.
3. **Default context capacity.** Each 32K tokens of capacity costs about 0.68 GB of expert store in FP16. Proposal: 32,768 by default, larger as a load option.
4. **File.** Proposal: the Unsloth `UD-Q4_K_M` file, the one Splash recommends from 24 GB, so the comparison runs on identical weights.

## Measurements requested on the device

In this order. None was run.

1. **Header dump** of the Qwen4 GGUF on the device: metadata and tensor directory only. A few seconds of reading. It settles the byte budget, the quantization types and whether the prediction block is in the file.
2. **Metal budget**: `recommendedMaxWorkingSetSize` and free memory with the usual applications open.
3. **Splash baseline**, [QWEN4-02](speed.md#baseline): the full protocol with Splash's own counters.
4. **Router trace**, [QWEN4-03](speed.md#qwen4-03--how-many-experts-must-stay-resident): needs the trace tool of work package 3 and llama.cpp on the device.

## Sources and license

Splash 1.9.1 at `4250b866` is Apache-2.0. llama.cpp at `fb681a34` is MIT. These notes describe techniques and cite sources. They copy no code. A change that copies or translates a kernel or a decode table adds the license text and attribution in the same commit, as the [Splash study](../../splash/README.md#license) states.
