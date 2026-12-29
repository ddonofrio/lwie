# How LWIE runs Qwen3.5 on Apple M5 Pro

A long prompt exposes thousands of input tokens at once. During generation the next input becomes known only after the current token has been selected. LWIE uses that difference to choose how often it reads weights, where it stores intermediate results and how much work it submits together.

This walkthrough follows the text path for **OmniCoder-9B Q8_0** in LWIE 0.0.1. The [module descriptor](../../modules/apple-m5-pro/qwen3.5/plugin/src/lib.rs) defines the defaults. The [profile](../../profiles/omnicoder-9b.json) supplies the chat template and sampling policy. A [compatible model](selection.md) can reuse the same schedule with a different profile.

```text
Load once              GGUF directory → tensor bindings → GPU buffers and pipelines
                                           ↓
Prompt                 known positions → blocks by layer → K/V and recurrent state
                                           ↓
First output           last input position → vocabulary selection → token ID
                                           ↓
Generation             one new position → update state → select → emit → repeat
```

## Load once and reuse the layout

The [binder](../../modules/apple-m5-pro/qwen3.5/compute/src/qwen35.rs) knows the exact shapes of the 427 trunk tensors and the order of the 32 mixers. Each group uses three recurrent layers followed by a full-attention layer. The [binding plan](../../modules/apple-m5-pro/qwen3.5/compute/src/model_bindings.rs) turns names into buffer slices. Each layer can refer directly to its weights and scratch offsets during inference.

The [resident session](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) reads the GGUF into its destination buffers. The token table stays mapped from the file, and a [resident buffer](../../modules/apple-m5-pro/qwen3.5/compute/src/embedding_table.rs) holds the rows that the session reads. Keep the file unchanged while the model is loaded. The session lays out the feed-forward down projection in tiles and splits selected Q8_0 data into planes that match the [weight readers](../../modules/apple-m5-pro/qwen3.5/compute/src/weights.rs). This pays the rearrangement cost at load time. The [Metal bridge](../../modules/apple-m5-pro/qwen3.5/compute/src/native_encoder.m) and [pipeline setup](../../modules/apple-m5-pro/qwen3.5/compute/src/native_encoder.rs) prepare GPU access to the weight buffers and compile the kernel entry points. The CPU and GPU share physical memory on this target. Each additional pass over a large intermediate still consumes bandwidth.

The [decode workspace](../../modules/apple-m5-pro/qwen3.5/compute/src/decode_workspace.rs) keeps the state each layer needs across tokens and recycles short-lived buffers across successive layers. A larger context reserves more memory for attention. Reset starts a fresh sequence with the prepared weights and pipelines still resident.

## Prefill distributes work across known positions

The [prompt planner](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs) processes a block layer by layer. One matrix projection can use a weight row across many input positions. The [FP16 kernels](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_half.metal) stage the quantized weights for a block, use half-precision matrix operands and accumulate projection products in FP32. Some intermediate stores use half precision. This reduces operand traffic while keeping a wider accumulator.

For wide prompts, [automatic selection](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) prefers blocks of 1,024 positions and favors 2,048 for FP16 prompts longer than 2,048 positions. The planner can fall back to a smaller plan when device memory limits constrain allocation. For a full block, doubling the width halves the number of staging operations per position. The planner budgets another 144 MiB of workspace for that width. Up to four neighbouring blocks, or eight from 90,000 tokens on, [share one FP16 expansion](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_shared.rs) of each tensor: the encoder records them and interleaves their work, without changing a kernel or an operand. With the prediction head and three prefix copies loaded, prompts of 7,169 to 32,000 tokens share between three, and those from 90,000 on between six. Each block less takes 67 MB off the peak. Prompts with several blocks use up to 537 MB of scratch, or 805 MB with eight, for this while they run. The rest runs as a block of complete 32-position tiles and a padded one for the last partial tile. A prompt of 2 to 16 positions runs in [exact passes](../../.agents/investigations/prefill-06.md), which equal plain steps bit for bit. The FP16 route begins at 257 positions. Embeddings take faster short routes, described in the [embeddings decision](embeddings.md#short-inputs). The last input position of a longer prompt has its own schedule. It goes through the token path to select the first output.

The [prompt attention policy](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_dispatch.rs) can read individual queries or compute [block products](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_attention_block.metal). The automatic policy selects block products when the last position in the block can see at least 64 keys. Query count, available kernels and layout determine the applicable implementation. This lets longer blocks share work across query rows while smaller inputs keep setup costs low.

A follow-up prompt can [resume after the prefix it shares](../../modules/apple-m5-pro/qwen3.5/plugin/README.md#shared-prompt-prefixes) with the previous request. K/V slots are per position and stay in place. The recurrent states cover the whole sequence, so each recurrent layer copies its own at the end of a full block, and the next request continues the same block schedule from there.

## Decode reduces traffic per generated token

The [resident schedule](../../modules/apple-m5-pro/qwen3.5/compute/src/forward.rs) encodes the layers in dependency order. A token passes through many kernels. The [native submission](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) waits for the selected output at the command boundary. Keeping layer dependencies on the GPU saves a host round trip between successive operations.

| Work on each step | What the module does | Why it matters |
| --- | --- | --- |
| Residual and normalization | [Residual RMS](../../modules/apple-m5-pro/qwen3.5/compute/src/residual_rms.metal) adds a projected result and produces normalized input for the next operation. | The two operations share one dispatch and reuse the residual data. |
| Feed-forward expansion | The [gate and up kernel](../../modules/apple-m5-pro/qwen3.5/compute/src/ffn_gate_up.metal) reads an activation fragment once for a pair of rows and writes `SiLU(gate) × up`. | The down projection receives one vector. Separate expanded gate and up vectors would each need a write and a read. |
| Recurrent mixers | The [Gated DeltaNet schedule](../../modules/apple-m5-pro/qwen3.5/compute/src/recurrent_dispatch.rs) projects both gates together and advances the convolution history and [delta state](../../modules/apple-m5-pro/qwen3.5/compute/src/delta_step.metal) in place. | Each recurrent layer carries fixed-size state across tokens, keeping its update cost independent of the length of the attention history. |
| Attention | [FP16 K/V storage](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_inputs.rs) feeds a [chunked reader](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_chunked.metal). The [reader policy](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_dispatch.rs) adapts the reduction to the number of visible positions. | Half precision uses two bytes per cache element. Chunking distributes long scans over threadgroups and requires a merge of partial results. |
| Vocabulary | The [Q8_0 selector](../../modules/apple-m5-pro/qwen3.5/compute/src/vocab_prune.rs) uses high bits and error bounds, establishes an exact cutoff from seed rows and evaluates possible winners with the original weights. | Rows safely below the cutoff can skip the remaining precision work. The [selection kernels](../../modules/apple-m5-pro/qwen3.5/compute/src/vocab_prune.metal) keep that decision on the GPU. |

The default single-token attention reader is chunked. The automatic matrix policy targets rows in a multi-row launch that can see at least 2,048 positions. With a prediction head every row that sees at least 3,000 positions takes the matrix reader, in plain steps too, so the position alone chooses the reader ([ATTN-04](../../.agents/investigations/attn-04.md)). The [shared K/V reader](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_shared.metal) belongs to the selectable legacy attention path. It stages a K/V head for four query heads in a threadgroup. These alternatives trade staging and reduction work against repeated cache reads.

## Workload-specific paths

**Ordinary pairs.** The [paired defaults](../../modules/apple-m5-pro/qwen3.5/compute/README.md#paired-generation-defaults) apply when one native session advances two sequences. The [first projection cache](../../modules/apple-m5-pro/qwen3.5/compute/src/first_projection.rs) restores exact layer-zero results when both tokens hit. Its 256 slots reuse idle prompt storage. The [five-bit screen](../../modules/apple-m5-pro/qwen3.5/compute/src/paired_sampling.rs) uses an additional 128,133,120 bytes for tighter candidate bounds with the recommended sampler, then scores finalists at Q8_0. Setup checks the sampler, device, shared workspace and available memory. Full vocabulary scoring serves the pair when the screen is unavailable. The current public SDK serves one sequence per resident instance. Measure paired effects on their own workload.

**Multi-token prediction (MTP).** The module loads a [prediction head](../../modules/apple-m5-pro/qwen3.5/plugin/README.md#multi-token-prediction) when its file is beside the model. The [adaptive loop](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs) takes proposals from the head or from repeated text, chooses their number from recent acceptance and verifies up to eight positions per pass against the target. The [benchmark build](../../benchmarks/omnicoder-mtp.md#measure-four-token-proposals) adds a fixed depth of four. An accepted prefix can amortize target work across several outputs. Head storage, draft generation, verification and state recovery all cost resources. The acceptance rate and the remaining output budget influence the result.

**Precision.** FP16 operands and cache values introduce rounding. Exact selection concerns the candidates under the module's scoring arithmetic. End-to-end parity is a separate check on the specific GGUF, prompts, sampler and seeds. Use the [module checks](../../modules/DEVELOPMENT.md) to test both levels.

## What the evidence establishes

The [loaded-request verification](../../benchmarks/results/sdk-2026-12-20/README.md) checks output parity and timing uncertainty for the standalone, SDK and HTTP paths at 100K. It isolates delivery boundaries. The [stock comparison protocol](../../benchmarks/README.md) instead pins llama.cpp at `7b923e60af99239b876f33c192b736623ab573cf`. The [stock adapter](../../benchmarks/adapters/llama.cpp) requests GPU offload, Flash Attention and FP16 K/V. Both engines use the same target weights. Compare like-for-like output boundaries, since the prompt timing endpoints include different work.

The [two-sequence experiment](../../benchmarks/results/paired-0.0.1/README.md) verified exact sampled IDs and confirmed that both dispatches ran. The two lanes generated identical output sequences. Observed savings fell outside the study's precision criterion. The measurements cover that specific native pair.

The code establishes which reads, stores and dispatches each path performs. The size of any speed advantage depends on the device, workload and baseline. Attribute a time saving to a technique only after a [controlled comparison](../../modules/research.md) changes that technique while holding the other conditions fixed.
