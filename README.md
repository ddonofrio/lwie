# <img src="docs/assets/little-whale-logo.png" width="96" height="96" align="absmiddle" alt="Little Whale"> LWIE (Little Whale Inference Engine)

**Less time to the first token. More tokens per second.**

LWIE, pronounced *Louie*, is an inference optimization framework that combines a modular inference engine, an AI agent-assisted development methodology, and a reproducible testing system. I designed it to enable you to adapt and optimize the engine for your specific combination of model and hardware, experimentally validate each improvement, and, if you wish, share your optimizations with the community through my GitHub repository.

Louie began as a small experiment to test a simple hypothesis: could a specialized inference engine extract more performance from a specific model and hardware combination than existing general-purpose engines? What started as an investigation into memory layout and GPU efficiency evolved into a framework for systematically discovering, implementing, and validating inference optimizations.

**Beta · 0.59.3-beta.** [Build, install and verify LWIE on a Mac](docs/install.md). Try the [Rust SDK](sdk/README.md) on Apple M5 Pro. Explore the [design](docs/README.md) or the [contributor guide](DEVELOPMENT.md).

## Features

Performance is Louie's highest priority. Its objective is to outperform competing inference engines in every performance benchmark. For this reason, Louie also incorporates features specifically designed to contribute to overall performance and resource efficiency, such as the following:

| Feature | Description | Why it matters |
|--------|--------|--------|
| **Embeddings for Free** | Reuses the already loaded model to provide embeddings through an OpenAI-compatible API. Both services share the same process and the same model weights, without loading a second model. The embedding service is on by default with Qwen3.5 models and consumes no additional GPU resources while idle. | Many use cases, such as coding assistants and RAG systems, require both text generation and embeddings. Reusing a single model avoids duplicating model weights and allows the available memory to be dedicated to optimizing performance or expanding the context window. |
| **Intelligent Prefix Caching** | Reuses previously computed attention and recurrent states when consecutive requests share a common prompt prefix, avoiding redundant processing of cached tokens. | Agentic workflows and multi-turn conversations repeatedly submit large portions of the same context. Reusing previously computed states reduces prefill time and time to first token. |
| **Concurrent Token Counting** | Provides an independent token-counting mechanism that operates concurrently with inference, using the model's tokenizer without loading additional model weights. | Applications can calculate token budgets, manage context windows, and prepare subsequent requests without waiting for ongoing generation to finish. |
| **Adaptive Multi-Token Prediction** | Dynamically adjusts the number of speculative tokens proposed according to recent acceptance rates, verifying multiple candidates in a single target-model pass. | Generating multiple accepted tokens per verification pass can increase throughput by amortizing computation and memory access across several output tokens. |
| **Automatic Module Selection** | Automatically selects a compatible execution module based on the detected hardware, model architecture, and actual model tensors. | Users benefit from specialized implementations without manually selecting hardware-specific execution paths or configuring architecture-specific optimizations. |
| **Persistent Model Residency** | Keeps prepared model weights, optimized memory layouts, and GPU pipelines resident across successive requests. | Avoids repeated model loading, weight rearrangement, and GPU pipeline initialization, reducing request latency and amortizing initialization costs. |

All these features follow a common design principle: maximizing the utilization of available resources, avoiding redundant work, and dedicating as much computational capacity and memory as possible to inference. The following benchmarks demonstrate how this approach translates into real-world performance.

## Performance

Performance evaluation is an integral part of Louie's development methodology. Every optimization is evaluated through a documented and reproducible experimental framework, with particular attention to measurement accuracy, output fidelity, and the comparability of results across inference engines.

### Methodology

**Experimental methodology.** Benchmarks are conducted under controlled hardware and thermal conditions, monitoring GPU temperature and clock frequency to minimize measurement variability. Engine versions, configurations, experimental conditions, raw measurements, and reproduction procedures are documented.

[Benchmark methodology](benchmarks/README.md) · [Controlled testing environment](benchmarks/steady.md)

**Validation methodology.** Performance improvements are evaluated alongside output correctness and fidelity. Repeated measurements, controlled comparisons, and predefined acceptance criteria provide the experimental basis for validating each optimization.

[Research methodology](modules/research.md) · [Qwen4 fidelity protocol](benchmarks/qwen4-fidelity.md)

Selected examples from the published benchmarks on Apple M5 Pro (Mac mini, 24 GiB unified memory). The full reports contain all results, measurement conditions, raw data and limitations.

### Qwen4-35B-A3B — LWIE vs. Splash

Qwen4-35B-A3B UD-IQ4_XS · LWIE 0.58.1-alpha vs. Splash 1.9.1 · 1,024 output tokens · 2026-12-28.

<table>
<tr>
<td width="50%" valign="top"><img src="benchmarks/results/qwen4-beside-splash/charts/generation-short-sampled.png" alt="Short-prompt generation: up to 188.2 vs. 118.3 tokens/s on new code (+59.1%)." width="100%"><br>Short-prompt generation: up to 188.2 vs. 118.3 tokens/s on new code (+59.1%).</td>
<td width="50%" valign="top"><img src="benchmarks/results/qwen4-beside-splash/charts/first-token-short-sampled.png" alt="Time to first token: 0.11 vs. 0.52 s on new code (78.8% lower; lower is better)." width="100%"><br>Time to first token: 0.11 vs. 0.52 s on new code (78.8% lower; lower is better).</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="benchmarks/results/qwen4-beside-splash/charts/generation-edit-sampled.png" alt="Edited text generation: LWIE 418–479 vs. Splash 194–224 tokens/s." width="100%"><br>Edited text generation: LWIE 418–479 vs. Splash 194–224 tokens/s.</td>
<td width="50%" valign="top"><img src="benchmarks/results/qwen4-beside-splash/charts/request-short-sampled.png" alt="Whole request: 5.55 vs. 9.15 s on new code (39.3% lower; lower is better)." width="100%"><br>Whole request: 5.55 vs. 9.15 s on new code (39.3% lower; lower is better).</td>
</tr>
</table>

These are selected results, not a claim of superiority on every workload. Splash uses less memory in most measured cases; some long-context results overlap. Output fidelity was not scored on this particular build.

[Full performance report — LWIE vs. Splash](benchmarks/results/qwen4-beside-splash/report.md) · [Method](benchmarks/qwen4-comparison.md#the-short-plan-with-the-default-settings) · [Reproduction](benchmarks/qwen4-comparison.md#run-it)

### Qwen3.5 (OmniCoder-9B) — LWIE vs. llama.cpp

OmniCoder-9B Q8_0 · LWIE 0.41.0-alpha vs. llama.cpp 7b923e60 · coding prompts of 10K to 110K tokens · 1,024 output tokens · 2026-12-26.

<table>
<tr>
<td width="50%" valign="top"><img src="benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/04-single-request-prefill-mtp-off.png" alt="Prefill without MTP: 949.80 vs. 565.68 tokens/s at 110K (+67.9%)." width="100%"><br>Prefill without MTP: 949.80 vs. 565.68 tokens/s at 110K (+67.9%).</td>
<td width="50%" valign="top"><img src="benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/01-single-request-generation-mtp-on.png" alt="Generation with MTP: 54.15 vs. 41.88 tokens/s at 110K (+29.3%)." width="100%"><br>Generation with MTP: 54.15 vs. 41.88 tokens/s at 110K (+29.3%).</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/03-full-request-speedup-mtp-off.png" alt="Full-request speedup without MTP: 1.52× at 110K." width="100%"><br>Full-request speedup without MTP: 1.52× at 110K.</td>
<td width="50%" valign="top"><img src="benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/03-full-request-speedup-mtp-on.png" alt="Full-request speedup with MTP: LWIE 1.67× vs. llama.cpp 1.03× at 110K, relative to llama.cpp without MTP." width="100%"><br>Full-request speedup with MTP: LWIE 1.67× vs. llama.cpp 1.03× at 110K, relative to llama.cpp without MTP.</td>
</tr>
</table>

The advantages are particularly evident at longer contexts. The coding prompt accepts nearly every draft; the full report also covers prose, memory, variability and parallel requests.

[Full performance report — LWIE vs. llama.cpp](benchmarks/results/omnicoder-m5-pro-v4/report.md) · [Method](benchmarks/results/omnicoder-m5-pro-v4/method.md) · [Reproduction](benchmarks/results/omnicoder-m5-pro-v4/reproduce.md)

Every other speed figure in this repository is [being measured again](benchmarks/results/README.md#speed-is-being-measured-again).

## Try a local model

On Apple M5 Pro with macOS 27, install the command line tools with the macOS 27 SDK, and stable Rust. With [OmniCoder-9B Q8_0](profiles/README.md) already on your machine, run these commands from the repository root.

```sh
./lwie -m omnicoder
```

The first invocation builds the release binaries. Lwie finds the GGUF, selects its settings and prints the local [OpenAI-compatible endpoint](daemon/README.md). The same service answers clients of the [Anthropic format](daemon/README.md#anthropic-messages). Use `Ctrl+C` to leave the logs. The daemon keeps the model ready. Reconnect for chat, free model memory or stop the service with the [CLI](cli/README.md).

```sh
./lwie --console
./lwie eject omnicoder-9b
./lwie stop
```

Multi-token prediction with OmniCoder needs a 259 MB prediction head beside the model. [One script](docs/install.md#5-verify-the-model) creates it, and `./lwie status` says whether it is in use.

To run Qwen4-35B-A3B, follow [its guide](modules/apple-m5-pro/qwen4/guide.md). It covers the model and draft files and the build of its module, which `./lwie` leaves out.

Use `./lwie -m /path/to/model.gguf --help` to inspect model-specific controls. Use the [embedded SDK](sdk/README.md) when your application owns the model.

## How Lwie runs a model

An application gives the SDK a GGUF file. Lwie checks the hardware and the actual tensors, then chooses a compatible module before loading the weights. The module owns everything from the layout of those weights to the last kernel dispatched to the GPU.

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

The first target pairs Qwen3.5 with Apple M5 Pro, starting with OmniCoder-9B Q8_0. The second pairs Qwen4-35B-A3B with the same chip. Each module selects its hardware optimizations automatically. Performance acceptance requires a measured comparison through the SDK and service. A separate model profile supplies the recommended chat template and sampling settings. This lets compatible fine-tunes share one implementation.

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
| [grammar](modules/grammar/README.md) | Holding a reply to a JSON format or to declared function calls |
| [fan](fan/README.md) | Holding the fan at its maximum while the model works |
| [benchmarks](benchmarks/README.md) | Recording and reproducing matched measurements |
| [Checks](scripts/README.md) | Verifying a change locally, building, and creating the prediction head |
| [Review template](.github/PULL_REQUEST_TEMPLATE.md) | Preparing a pull request |

LWIE is distributed under the [GNU Affero General Public License, version 3](LICENSE).
