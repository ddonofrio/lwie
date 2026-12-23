# Qwen4-35B-A3B on Apple M5 Pro · design

**Status: design on paper. No code exists and nothing here was measured by LWIE.** The goal is to run Qwen4-35B-A3B on the 24 GiB Mac mini faster than Splash runs it on that same machine, with the same settings the maintainer serves it with today. The [investigation journal](../../../.agents/investigations/README.md) tracks it as QWEN4-01.

The design is split. This folder holds the frame that every part shares. Each remaining part is a design task with its own ticket, so that one designer can hold one part in full.

| Note | Content |
| --- | --- |
| [Target and baseline](baseline.md) | The Splash launch to match, the fidelity contract, and how the baseline and its noise are measured |
| [Where the advantage is](opportunities.md) | The request on this machine in bytes and milliseconds, and the ranked places to look |
| [Architecture reference](architecture.md) | What the model computes: sizes, tensors and the forward pass |

## What is fixed

1. **The number to beat is what Splash does on this Mac.** The maintainer's launch records 103.9 and 110.3 tokens/s on code with vision on. The [baseline protocol](baseline.md#baseline-protocol) measures it again with its noise before any LWIE figure is compared.
2. **Every parameter equals the maintainer's Splash launch**: file, context capacity, key/value format, draft block, reasoning effort and sampling. [The table](baseline.md#reference-configuration) lists them.
3. **Fidelity is judged against Splash: 98% agreement.** [The contract](baseline.md#fidelity-contract) says how it is counted.
4. **The method is the project's own.** [How to find a faster way](../../research.md) applies in full: start from the real request, count the bytes that cross each memory boundary, use what this exact chip and memory size allow, and add up the small gains. The architecture reference says what to compute. It gives no advantage by itself: an engine that computes the same steps the same way as Splash runs at Splash's speed.

## Open with the maintainer

Both stay open in every design task until the maintainer answers.

1. **Draft.** Use the same DFlash2 draft model as the Splash launch, or draft with the model's own prediction block and give the 790 MB to experts.
2. **Images.** Serve images in the first version, as the launch does, or text first.

## Design tasks

Each task reads this folder first, designs on paper, writes one note here and its [hypothesis records](../../research.md#2-turn-a-clue-into-a-hypothesis) in the journal, and lists the implementation tickets that follow from it. A task specifies its measurements. It runs none.

| Task | Ticket | Journal | Starts from |
| --- | --- | --- | --- |
| Byte map of the 24 GiB | [#35](https://github.com/ddonofrio/lwie/issues/35) | QWEN4-08 | [More experts in memory](opportunities.md#1--more-experts-in-memory) |
| Expert miss path and on-disk layout | [#36](https://github.com/ddonofrio/lwie/issues/36) | QWEN4-03, QWEN4-04 | [A cheaper miss](opportunities.md#2--a-cheaper-miss) |
| Speculation loop for a mixture of experts | [#37](https://github.com/ddonofrio/lwie/issues/37) | QWEN4-05 | [Speculation](opportunities.md#3--speculation-that-knows-it-is-a-mixture-of-experts) |
| Token-path kernels and dispatch budget | [#38](https://github.com/ddonofrio/lwie/issues/38) | QWEN4-06 | [The token path](opportunities.md#4--the-token-path) |
| Exact top-k selection on the 4-bit head | [#39](https://github.com/ddonofrio/lwie/issues/39) | QWEN4-07 | [The output head](opportunities.md#5--the-output-head) |
| Prompt path, state reuse and images | [#40](https://github.com/ddonofrio/lwie/issues/40) | QWEN4-09 | [Time to the first token](opportunities.md#6--time-to-the-first-token) |

The first three interact through one resource, the bytes of expert store, so their notes state what each assumes of the others.

## Sources and license

Splash 1.9.1 at `4250b866` is Apache-2.0. llama.cpp at `fb681a34` is MIT. These notes describe techniques and cite sources. They copy no code. A change that copies or translates a kernel or a decode table adds the license text and attribution in the same commit, as the [Splash study](../../splash/README.md#license) states.
