# <img src="docs/assets/little-whale-logo.png" width="96" height="96" align="absmiddle" alt="Little Whale"> LWIE (Little Whale Inference Engine)

**Less time to the first token. More tokens per second.**

LWIE, pronounced *Louie*, is an inference optimization framework that combines a modular inference engine, an AI agent-assisted development methodology, and a reproducible testing system. I designed it to enable you to adapt and optimize the engine for your specific combination of model and hardware, experimentally validate each improvement, and, if you wish, share your optimizations with the community through my GitHub repository.

LWIE began as a small experiment to test a simple hypothesis: could a specialized inference engine extract more performance from a specific model and hardware combination than existing general-purpose engines? What started as an investigation into memory layout and GPU efficiency evolved into a framework for systematically discovering, implementing, and validating inference optimizations.

**Beta · 0.60.0-beta.** [Build, install and verify LWIE on a Mac](docs/install.md). Try the [Rust SDK](sdk/README.md) on Apple M5 Pro. Explore the [design](docs/README.md) or the [contributor guide](DEVELOPMENT.md).

## Features

Performance is LWIE's highest priority. Its objective is to outperform competing inference engines in every performance benchmark. For this reason, LWIE also incorporates features specifically designed to contribute to overall performance and resource efficiency, such as the following:

| Feature | Description | Why it matters |
|--------|--------|--------|
| **Embeddings for Free** | Reuses the already loaded model to provide embeddings through an OpenAI-compatible API. Both services share the same process and the same model weights, without loading a second model. The embedding service is on by default with Qwen3.5 models and consumes no additional GPU resources while idle. | Many use cases, such as coding assistants and RAG systems, require both text generation and embeddings. Reusing a single model avoids duplicating model weights and allows the available memory to be dedicated to optimizing performance or expanding the context window. |
| **Intelligent Prefix Caching** | Reuses previously computed attention and recurrent states when consecutive requests share a common prompt prefix, avoiding redundant processing of cached tokens. | Agentic workflows and multi-turn conversations repeatedly submit large portions of the same context. Reusing previously computed states reduces prefill time and time to first token. |
| **Concurrent Token Counting** | Provides an independent token-counting mechanism that operates concurrently with inference, using the model's tokenizer without loading additional model weights. | Applications can calculate token budgets, manage context windows, and prepare subsequent requests without waiting for ongoing generation to finish. |
| **Adaptive Multi-Token Prediction** | Dynamically adjusts the number of speculative tokens proposed according to recent acceptance rates, verifying multiple candidates in a single target-model pass. | Generating multiple accepted tokens per verification pass can increase throughput by amortizing computation and memory access across several output tokens. |
| **Automatic Module Selection** | Automatically selects a compatible execution module based on the detected hardware, model architecture, and actual model tensors. | Users benefit from specialized implementations without manually selecting hardware-specific execution paths or configuring architecture-specific optimizations. |
| **Persistent Model Residency** | Keeps prepared model weights, optimized memory layouts, and GPU pipelines resident across successive requests. | Avoids repeated model loading, weight rearrangement, and GPU pipeline initialization, reducing request latency and amortizing initialization costs. |
| **Resident model memory** | LWIE is built for maximum performance, so a loaded model keeps its memory resident from its first request until you unload it: no request pays a delay after an idle pause (today about 19 ms remain on the first request after a pause, which is not noticeable; the goal is zero). If you prefer to give memory back while idle, set `LWIE_KEEP_RESIDENT_SECONDS`: for example `180` behaves like llama.cpp (3 minutes) and `600` like Splash (10 minutes). LWIE reads it when the service starts, so set it before, or run `lwie restart` with it set. | We assume that a loaded model is a model you want to work with; if not, unload it. |

All these features follow a common design principle: maximizing the utilization of available resources, avoiding redundant work, and dedicating as much computational capacity and memory as possible to inference. The following benchmarks demonstrate how this approach translates into real-world performance.

## Performance

Performance evaluation is an integral part of LWIE's development methodology. Every optimization is evaluated through a documented and reproducible experimental framework, with particular attention to measurement accuracy, output fidelity, and the comparability of results across inference engines.

### Methodology

**Experimental methodology.** Benchmarks are conducted under controlled hardware and thermal conditions, monitoring GPU temperature and clock frequency to minimize measurement variability. In the comparisons below, the fan is held at its maximum for LWIE and for the other engine alike, and each process starts from a cooled GPU, so heat does not favor either side. Engine versions, configurations, experimental conditions, raw measurements, and reproduction procedures are documented.

[Benchmark methodology](benchmarks/README.md) · [Controlled testing environment](benchmarks/steady.md)

**Validation methodology.** Performance improvements are evaluated alongside output correctness and fidelity. Repeated measurements, controlled comparisons, and predefined acceptance criteria provide the experimental basis for validating each optimization.

[Research methodology](modules/research.md) · [Qwen4 fidelity protocol](benchmarks/qwen4-fidelity.md)

Selected examples from the published benchmarks on Apple M5 Pro (Mac mini, 24 GiB unified memory). The full reports contain all results, measurement conditions, raw data and limitations.

### Qwen4-35B-A3B — LWIE vs. Splash

Qwen4-35B-A3B UD-IQ4_XS · LWIE 0.59.3-beta vs. Splash 1.9.1, each engine with its own DFlash draft · temperature 1.0, top-p 0.95, top-k 20 · 1,024 output tokens, and about 430 to 1,024 where a text is rewritten · 2026-12-30.

<table>
<tr>
<td width="50%" valign="top"><img src="benchmarks/results/qwen4-beside-splash-v2/charts/generation-short-sampled.png" alt="Short-prompt generation: up to 182.1 vs. 113.2 tokens/s on the Go function (+33.8% to +60.8% across the four prompts)." width="100%"><br>Short-prompt generation: up to 182.1 vs. 113.2 tokens/s on the Go function (+33.8% to +60.8% across the four prompts).</td>
<td width="50%" valign="top"><img src="benchmarks/results/qwen4-beside-splash-v2/charts/request-short-sampled.png" alt="Whole request: 5.71 vs. 9.56 s on the Go function (40.3% lower; lower is better)." width="100%"><br>Whole request: 5.71 vs. 9.56 s on the Go function (40.3% lower; lower is better).</td>
</tr>
</table>

LWIE is ahead at every measured point of speed, from short prompts to 129,000 tokens. The first token of a prompt of about 40 tokens comes after 0.08 vs. 0.52 s on the Go function. After 4,000 to 129,000 tokens, at temperature 0, it comes 6% to 10% sooner. Rewritten texts run at 420–474 vs. 195–218 tokens/s. These are selected results, not a claim of superiority on every workload. Splash uses less memory in most measured cases: by at most 0.8 GB in the process, and by up to 1.4 GB in the wired memory of the whole Mac. LWIE 0.59.3-beta passes the output fidelity protocol.

[Full performance report — LWIE vs. Splash](benchmarks/results/qwen4-beside-splash-v2/report.md) · [Method](benchmarks/qwen4-comparison.md#the-short-plan-with-the-default-settings) · [Reproduction](benchmarks/qwen4-comparison.md#run-it)

### Qwen3.5 (OmniCoder-9B) — LWIE vs. llama.cpp

OmniCoder-9B Q8_0 · LWIE 0.59.18-beta vs. llama.cpp 7b923e60 · coding prompts of 10K to 125K tokens · 1,024 output tokens · temperature 0 · 2026-12-30 to 2026-12-31.

<table>
<tr>
<td width="50%" valign="top"><img src="benchmarks/results/omnicoder-m5-pro-v6/data/results/figures/generation-mtp-on.png" alt="Generation with MTP: 99.5 vs. 39.2 tokens/s at 125K (+154.0%), LWIE with adaptive MTP (its default) vs. llama.cpp with 4 drafts." width="100%"><br>Generation with MTP: 99.5 vs. 39.2 tokens/s at 125K (+154.0%), LWIE with adaptive MTP (its default) vs. llama.cpp with 4 drafts.</td>
<td width="50%" valign="top"><img src="benchmarks/results/omnicoder-m5-pro-v6/data/results/figures/speedup-mtp-on.png" alt="Full-request speedup with MTP: LWIE with adaptive MTP 2.20× vs. llama.cpp with 4 drafts 1.01× at 125K, relative to llama.cpp without MTP. Without MTP, LWIE is at 1.71×." width="100%"><br>Full-request speedup with MTP: LWIE with adaptive MTP 2.20× vs. llama.cpp with 4 drafts 1.01× at 125K, relative to llama.cpp without MTP. Without MTP, LWIE is at 1.71×.</td>
</tr>
</table>

MTP is multi-token prediction: the engine guesses the next tokens, called drafts, and checks them in one pass. **Adaptive MTP** is LWIE's default with a prediction head: it chooses the number of drafts. llama.cpp runs with four.

Without MTP, LWIE reads the prompt at 1,030.9 vs. 531.0 tokens/s at 125K (+94.1%). In these coding replies nearly every draft is accepted, which is the best case for MTP. LWIE's generation lead with adaptive MTP is smaller on other text: at 10K tokens, +67% on code, +37% on conversation and +26% on prose. LWIE is ahead in all 172 comparisons of speed, and the smallest lead is 3.9%. It uses more memory in 23 of 129 comparisons, by up to 1.3 GB, all through the driver of several requests. The report lists each. The full report also covers memory, variability and parallel requests.

[Full performance report — LWIE vs. llama.cpp](benchmarks/results/omnicoder-m5-pro-v6/report.md) · [Method](benchmarks/results/omnicoder-m5-pro-v6/method.md) · [Reproduction](benchmarks/results/omnicoder-m5-pro-v6/reproduce.md)

### Qwen3.5 (OmniCoder-9B) — LWIE vs. oMLX

OmniCoder-9B, 8 bits (Q8_0 in LWIE, MLX in oMLX) · LWIE 0.59.18-beta vs. oMLX 0.8.10.dev1 · coding prompts of 10K to 125K tokens · 1,024 output tokens · temperature 0 · 2026-12-30 to 2026-12-31.

<table>
<tr>
<td width="50%" valign="top"><img src="benchmarks/results/omnicoder-omlx-m5-pro/data/results/figures/generation-mtp-on.png" alt="Generation with MTP: 99.5 vs. 41.9 tokens/s at 125K (+137.2%)." width="100%"><br>Generation with MTP: 99.5 vs. 41.9 tokens/s at 125K (+137.2%).</td>
<td width="50%" valign="top"><img src="benchmarks/results/omnicoder-omlx-m5-pro/data/results/figures/request-mtp-on.png" alt="Whole request with MTP: 131.5 vs. 165.6 s at 125K (20.6% lower; lower is better)." width="100%"><br>Whole request with MTP: 131.5 vs. 165.6 s at 125K (20.6% lower; lower is better).</td>
</tr>
</table>

Both engines choose their number of drafts: LWIE with adaptive MTP, its default, and oMLX with its own. OmniCoder comes without a prediction head, so both use the one of Qwen3.5-9B. The values are beside the better of oMLX's two memory limits, its default and `--memory-guard aggressive`. LWIE is timed through its SDK and oMLX through its HTTP service.

The coding replies accept nearly every draft, which is the best case for MTP. On other text LWIE's lead is much smaller. At 10K tokens its generation speed is +35.1% on code, +1.3% on conversation and +0.1% on prose, so the two engines are practically level on prose. Its whole request takes 19.1% less time on code, 2.9% less on conversation and 2.0% less on prose. On the coding prompts, LWIE's smallest lead in a whole request is 2.2% less time without MTP, at 10K, and 19.1% less time with it, at 20K. LWIE uses more memory on short prompts, by up to 2.5 GiB (10K conversation), and less on the longest ones. The report lists every point where LWIE does not lead.

[Full performance report — LWIE vs. oMLX](benchmarks/results/omnicoder-omlx-m5-pro/report.md) · [Method and differences](benchmarks/results/omnicoder-omlx-m5-pro/method.md) · [Reproduction](benchmarks/results/omnicoder-omlx-m5-pro/reproduce.md)

Every other speed figure in this repository is [provisional, unless its page says that it was measured on the steady testbed](benchmarks/results/README.md#which-speeds-are-final).

## Try a local model

On Apple M5 Pro with macOS 27, install the command line tools with the macOS 27 SDK, and stable Rust. With [OmniCoder-9B Q8_0](profiles/README.md) already on your machine, run these commands from the repository root.

```sh
./lwie -m omnicoder
```

The first invocation builds the release binaries. LWIE finds the GGUF, selects its settings and prints the local [OpenAI-compatible endpoint](daemon/README.md). The same service answers clients of the [Anthropic format](daemon/README.md#anthropic-messages). Use `Ctrl+C` to leave the logs. The daemon keeps the model ready. Reconnect for chat, free model memory or stop the service with the [CLI](cli/README.md).

```sh
./lwie --console
./lwie eject omnicoder-9b
./lwie stop
```

Multi-token prediction with OmniCoder needs a 259 MB prediction head beside the model. [One script](docs/install.md#5-verify-the-model) creates it, and `./lwie status` says whether it is in use.

To run Qwen4-35B-A3B, follow [its guide](modules/apple-m5-pro/qwen4/guide.md). It covers the model and draft files. `./lwie` builds the modules of both models.

Use `./lwie -m /path/to/model.gguf --help` to inspect model-specific controls. Use the [embedded SDK](sdk/README.md) when your application owns the model.

### Other file formats

GGUF is LWIE's format, and in principle it needs no other: it carries the weights, and arranging them in memory is work that the engine can do itself. To make your life easier, LWIE also loads Qwen3.5-9B and OmniCoder-9B directly from the folders that Hugging Face and MLX publish. Nothing is converted on disk.

```sh
./lwie -m /path/to/Qwen3.5-9B-MLX-4bit
```

[Which formats load, and what each one keeps of the weights](modules/checkpoint/README.md)

## How LWIE runs a model

An application gives the SDK a GGUF file, or a folder of safetensors that LWIE reads as one. LWIE checks the hardware and the actual tensors, then chooses a compatible module before loading the weights. The module owns everything from the layout of those weights to the last kernel dispatched to the GPU.

At load time, the module arranges the model weights for the selected GPU. Each subsequent request reuses that layout.

During prompt processing, a block of tokens shares the cost of staging the weights. During generation, the module keeps state on the GPU and combines operations to reduce memory traffic. See [how Qwen3.5 runs on Apple M5 Pro](docs/architecture/qwen35-metal.md) for the execution paths, trade-offs and evidence, and [the Qwen4 module](modules/apple-m5-pro/qwen4/README.md) for the map of its design.

```mermaid
flowchart LR
    App[Application] --> SDK[Native SDK]
    CLI[CLI] -->|Local commands| Daemon[Daemon]
    Client[HTTP client] --> Daemon
    Daemon --> SDK
    GGUF[GGUF header and tensor directory] --> SDK
    Profile[Model profile] --> SDK
    SDK -->|Select once| Module[Specialized module]
    Weights[Model weights] --> Module
    Module --> GPU[Target hardware]
```

LWIE pairs each supported model family with a specific chip. Each pair has its own module, which selects its hardware optimizations automatically, and is accepted only after a measured comparison against a reference engine through the SDK and the service. A separate model profile supplies the recommended chat template and sampling settings, so compatible fine-tunes share one implementation.

**Supported**
- Qwen3.5 and its family on Apple M5 Pro, for example OmniCoder-9B Q8_0, which was used for the tests
- Qwen4-35B-A3B on Apple M5 Pro

## Explore the project

| Start here | For |
| --- | --- |
| [Documentation](docs/README.md) | Architecture, model profiles and local inference |
| [Qwen4 guide](modules/apple-m5-pro/qwen4/guide.md) | Getting, starting and using Qwen4-35B-A3B |
| [Modules](modules/README.md) | Building and measuring a specialized implementation |
| [Development](DEVELOPMENT.md) | Making and reviewing a change |
| [Agent instructions](AGENTS.md) | Working with a coding agent |
| [Project records](.agents/README.md) | Finding the reasons and checks behind a change |
| [module-api](module-api/README.md) | Native interface for dynamically loaded modules |
| [sdk](sdk/README.md) | Embedding the Rust library |
| [cli](cli/README.md) | Loading a model, chatting and managing the service from a terminal |
| [profiles](profiles/README.md) | Choosing chat templates and generation defaults |
| [control](control/README.md) | Managing a local service from an application |
| [daemon](daemon/README.md) | Serving HTTP and configuring access |
| [checkpoint](modules/checkpoint/README.md) | Loading MLX models and original weights without converting them |
| [grammar](modules/grammar/README.md) | Holding a reply to a JSON format or to declared function calls |
| [fan](fan/README.md) | Holding the fan at its maximum while the model works |
| [benchmarks](benchmarks/README.md) | Recording and reproducing matched measurements |
| [Checks](scripts/README.md) | Verifying a change locally, building, and creating the prediction head |
| [Review template](.github/PULL_REQUEST_TEMPLATE.md) | Preparing a pull request |

LWIE is distributed under the [GNU Affero General Public License, version 3](LICENSE).
