<p align="center">
  <img src="docs/assets/little-whale-logo.png" width="128" height="128" alt="Little Whale">
</p>

# Little Whale Inference Engine (LWIE)

**Less time to the first token. More tokens per second.**

LWIE, pronounced *Louie*, is a native inference engine specialized for each combination of model architecture and hardware. At load time, the module arranges the model weights for the selected GPU. Each subsequent request reuses that layout.

During prompt processing, a block of tokens shares the cost of staging the weights. During generation, the module keeps state on the GPU and combines operations to reduce memory traffic. See [how Qwen3.5 runs on Apple M5 Pro](docs/architecture/qwen35-metal.md) for the execution paths, trade-offs and evidence.

**Development · 0.4.0-alpha.** [Build, install and verify LWIE on a Mac](docs/install.md). Try the [Rust SDK](sdk/README.md) on Apple M5 Pro. Explore the [design](docs/README.md) or the [contributor guide](DEVELOPMENT.md).

## Performance

[Try a local model](#try-a-local-model) · [Full v0.0.1 report](benchmarks/results/omnicoder-m5-pro-v2/report.md) · [Data and reproduction](#benchmark-data-and-reproduction)

**OmniCoder-9B Q8_0 on Apple M5 Pro, 24 GiB.** With multi-token prediction (MTP) enabled in both engines, a 10K coding request took a median **19.063 s in LWIE** and **23.687 s in llama.cpp** from prompt processing through response completion. In a separate round with MTP and [eight concurrent 10K requests](benchmarks/results/omnicoder-m5-pro-v2/report.md#scalability), llama.cpp delivered higher aggregate generation throughput.

The charts compare [LWIE v0.0.1 at a8eb13d0](https://github.com/ddonofrio/lwie/commit/a8eb13d0255e0100f3be0251149dcc1d5dc3f376) and [stock llama.cpp at 7b923e60](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) on the first request after loading. Each run used one sequence with 131,072 positions, a 10K–110K coding prompt and 1,024 greedy output tokens. Here, 1K means 1,000 formatted input tokens. The 10K and 20K points show medians over eight matched rounds. Each longer prompt had one matched round.

### Prefill speed

Prefill measures how many input tokens the engine processes per second. The timer ends at synchronized logits in llama.cpp and at fused greedy selection in LWIE.

![Input tokens per second with MTP off. At 110K, LWIE processed 846.72 and llama.cpp 555.23.](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/04-single-request-prefill-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/04-single-request-prefill-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v2/report.md#single-request-prefill) · [Full size](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/04-single-request-prefill-mtp-off.png)

![Input tokens per second with MTP on. At 110K, LWIE processed 808.07 and llama.cpp 502.94.](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/04-single-request-prefill-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/04-single-request-prefill-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v2/report.md#single-request-prefill) · [Full size](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/04-single-request-prefill-mtp-on.png)

### Generation speed

Generation starts at the first output token. Each response contributes 1,023 intervals between tokens.

![Generation with MTP off. At 110K, LWIE produced 22.04 tokens/s and llama.cpp 19.67.](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/01-single-request-generation-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/01-single-request-generation-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v2/report.md#single-request-generation) · [Full size](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/01-single-request-generation-mtp-off.png)

![Generation with MTP on. At 110K, LWIE produced 69.98 tokens/s and llama.cpp 41.30.](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/01-single-request-generation-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/01-single-request-generation-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v2/report.md#single-request-generation) · [Full size](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/01-single-request-generation-mtp-on.png)

### Full-request speedup

Both charts use **stock llama.cpp with MTP off as 1×** at each prompt length. Divide that reference time by each engine’s full request time. At 110K with MTP on, LWIE took 150.747 s and llama.cpp took 243.484 s. Against the common reference, those times correspond to 1.66× and 1.03×.

![Full-request speedup with MTP off. At 110K, LWIE reached 1.42 times the llama.cpp baseline.](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/03-full-request-speedup-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/03-full-request-speedup-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v2/report.md#full-request-speedup) · [Full size](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/03-full-request-speedup-mtp-off.png)

![Full-request speedup with MTP on for both engines, relative to llama.cpp with MTP off at each length.](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/03-full-request-speedup-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/03-full-request-speedup-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v2/report.md#full-request-speedup) · [Full size](benchmarks/results/omnicoder-m5-pro-v2/data/results/figures/first/03-full-request-speedup-mtp-on.png)

### Benchmark data and reproduction

The [v0.0.1 report](benchmarks/results/omnicoder-m5-pro-v2/report.md#figures) covers first use and reset, [two 50K requests](benchmarks/results/omnicoder-m5-pro-v2/report.md#single-vs-parallel), [parallel prefill](benchmarks/results/omnicoder-m5-pro-v2/report.md#parallel-prefill), [requests per hour](benchmarks/results/omnicoder-m5-pro-v2/report.md#end-to-end-throughput), [scaling](benchmarks/results/omnicoder-m5-pro-v2/report.md#scalability), [memory efficiency](benchmarks/results/omnicoder-m5-pro-v2/report.md#memory-efficiency) and [revision history](benchmarks/results/omnicoder-m5-pro-v2/report.md#revision-history). [MTP acceptance](benchmarks/results/omnicoder-m5-pro-v2/report.md#mtp-acceptance) covers code and prose. The [conversation replay](benchmarks/results/omnicoder-m5-pro-v2/report.md#conversation-parity-diagnostic) records where the engines chose different tokens after 770 matching output tokens.

[Measurement method](benchmarks/results/omnicoder-m5-pro-v2/method.md) · [Offline reproduction](benchmarks/results/omnicoder-m5-pro-v2/reproduce.md#rebuild-the-figures-offline) · [Evidence and checksums](benchmarks/results/omnicoder-m5-pro-v2/report.md#evidence-and-audit-tables)

<details>
<summary>Source runs and evidence archives</summary>

| Study | Settings | Runs (gzip) | Results |
| --- | --- | --- | --- |
| Single request · original schedule | [Manifest](benchmarks/results/omnicoder-m5-pro-v2/data/evidence/m5-omnicoder-v2/experiment.json) | [JSONL](benchmarks/results/omnicoder-m5-pro-v2/data/evidence/m5-omnicoder-v2/runs.jsonl.gz) | [Summary](benchmarks/results/omnicoder-m5-pro-v2/data/results/summary.json) |
| Single request · continuation | [Manifest](benchmarks/results/omnicoder-m5-pro-v2/data/evidence/m5-omnicoder-v2-short/experiment.json) | [JSONL](benchmarks/results/omnicoder-m5-pro-v2/data/evidence/m5-omnicoder-v2-short/runs.jsonl.gz) | [Summary](benchmarks/results/omnicoder-m5-pro-v2/data/results/summary.json) |
| 50K · 1 or 2 requests | [Manifest](benchmarks/results/omnicoder-m5-pro-v2/parallel-data/evidence/m5-omnicoder-v2-parallel-51200/experiment.json) | [JSONL](benchmarks/results/omnicoder-m5-pro-v2/parallel-data/evidence/m5-omnicoder-v2-parallel-51200/runs.jsonl.gz) | [Summary](benchmarks/results/omnicoder-m5-pro-v2/parallel-data/results/pair/summary.json) |
| 10K · 1 to 8 requests | [Manifest](benchmarks/results/omnicoder-m5-pro-v2/parallel-data/evidence/m5-omnicoder-v2-scaling-12288/experiment.json) | [JSONL](benchmarks/results/omnicoder-m5-pro-v2/parallel-data/evidence/m5-omnicoder-v2-scaling-12288/runs.jsonl.gz) | [Summary](benchmarks/results/omnicoder-m5-pro-v2/parallel-data/results/scale/summary.json) |

- Single requests · [Archive index](benchmarks/results/omnicoder-m5-pro-v2/data/evidence/volumes.json) · [Checksums](benchmarks/results/omnicoder-m5-pro-v2/data/SHA256SUMS)
- Parallel requests · [Archive index](benchmarks/results/omnicoder-m5-pro-v2/parallel-data/evidence/volumes.json) · [Checksums](benchmarks/results/omnicoder-m5-pro-v2/parallel-data/SHA256SUMS)

</details>

## Try a local model

On Apple M5 Pro, install the macOS command line tools and stable Rust. With [OmniCoder-9B Q8_0](profiles/README.md) already on your machine, run these commands from the repository root.

```sh
./lwie -m omnicoder
```

The first invocation builds the release binaries. Lwie finds the GGUF, selects its settings and prints the local [OpenAI-compatible endpoint](daemon/README.md). Use `Ctrl+C` to leave the logs. The daemon keeps the model ready. Reconnect for chat, free model memory or stop the service with the [CLI](cli/README.md).

```sh
./lwie --console
./lwie eject omnicoder-9b
./lwie stop
```

Use `./lwie -m /path/to/model.gguf --help` to inspect model-specific controls. Use the [embedded SDK](sdk/README.md) when your application owns the model.

## How Lwie runs a model

An application gives the SDK a GGUF file. Lwie checks the hardware and the actual tensors, then chooses a compatible module before loading the weights. The module owns everything from the layout of those weights to the last kernel dispatched to the GPU.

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

The first target pairs Qwen3.5 with Apple M5 Pro, starting with OmniCoder-9B Q8_0. The module selects its hardware optimizations automatically. Performance acceptance requires a measured comparison through the SDK and service. A separate model profile supplies the recommended chat template and sampling settings. This lets compatible fine-tunes share one implementation.

## Explore the project

| Start here | For |
| --- | --- |
| [Documentation](docs/README.md) | Architecture, model profiles and local inference |
| [Modules](modules/README.md) | Building and measuring a specialized implementation |
| [Development](DEVELOPMENT.md) | Making and reviewing a change |
| [Agent instructions](AGENTS.md) | Working with a coding agent |
| [Project records](.agents/README.md) | Finding the reasons and checks behind a change |
| [module-api](module-api/README.md) | Native interface for dynamically loaded modules |
| [sdk](sdk/README.md) | Embedding the Rust library |
| [profiles](profiles/README.md) | Choosing chat templates and generation defaults |
| [control](control/README.md) | Managing a local service from an application |
| [daemon](daemon/README.md) | Serving HTTP and configuring access |
| [benchmarks](benchmarks/README.md) | Recording and reproducing matched measurements |
| [Checks](scripts/README.md) | Verifying a change locally |
| [Review template](.github/PULL_REQUEST_TEMPLATE.md) | Preparing a pull request |

LWIE is distributed under the [GNU Affero General Public License, version 3](LICENSE).
