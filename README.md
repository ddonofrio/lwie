<p align="center">
  <img src="docs/assets/little-whale-logo.png" width="128" height="128" alt="Little Whale">
</p>

# Little Whale Inference Engine (LWIE)

**Less time to the first token. More tokens per second.**

LWIE, pronounced *Louie*, is a native inference engine specialized for each combination of model architecture and hardware. At load time, the module arranges the model weights for the selected GPU. Each subsequent request reuses that layout.

During prompt processing, a block of tokens shares the cost of staging the weights. During generation, the module keeps state on the GPU and combines operations to reduce memory traffic. See [how Qwen3.5 runs on Apple M5 Pro](docs/architecture/qwen35-metal.md) for the execution paths, trade-offs and evidence.

<<<<<<< HEAD
**Development · 0.20.0-alpha.** [Build, install and verify LWIE on a Mac](docs/install.md). Try the [Rust SDK](sdk/README.md) on Apple M5 Pro. Explore the [design](docs/README.md) or the [contributor guide](DEVELOPMENT.md).
=======
**Development · 0.20.2-alpha.** [Build, install and verify LWIE on a Mac](docs/install.md). Try the [Rust SDK](sdk/README.md) on Apple M5 Pro. Explore the [design](docs/README.md) or the [contributor guide](DEVELOPMENT.md).
>>>>>>> origin/main

## Performance

[Try a local model](#try-a-local-model) · [Full 0.5.0-alpha report](benchmarks/results/omnicoder-m5-pro-v3/report.md) · [Data and reproduction](#benchmark-data-and-reproduction)

**OmniCoder-9B Q8_0 on Apple M5 Pro, 24 GiB.** With multi-token prediction (MTP) enabled in both engines, a 10K coding request took **19.192 s in LWIE** and **23.687 s in llama.cpp** from prompt processing through response completion. A default LWIE load, which chooses its draft depth, took 15.592 s. With MTP and [eight concurrent 10K requests](benchmarks/results/omnicoder-m5-pro-v3/report.md#scalability), LWIE generated 87.06 tokens/s in total and llama.cpp 197.51.

The charts compare [LWIE 0.5.0-alpha at c079d8cc](https://github.com/ddonofrio/lwie/commit/c079d8cc051b43b70d18459b86d7782084db755b) and [stock llama.cpp at 7b923e60](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) on the first request after loading. Each run used one sequence with 131,072 positions, a 10K–110K coding prompt and 1,024 greedy output tokens. Here, 1K means 1,000 formatted input tokens. LWIE points show the midpoint of 2 rounds. The llama.cpp values were measured on 2026-12-21, with eight rounds at 10K and 20K and one at each longer prompt. [Control runs](benchmarks/results/omnicoder-m5-pro-v3/report.md#control-points) found a difference. v0.0.1 ran again beside the new version at four control points. It processed prompts up to 10.7% faster than in its published study, and its requests took up to 6.5% less time. The cause is unknown. llama.cpp was not measured again, so part of LWIE's lead in prefill and request time may come from this change. Generation speed passed every check.

### Prefill speed

Prefill measures how many input tokens the engine processes per second. The timer ends at synchronized logits in llama.cpp and at fused greedy selection in LWIE.

**The two engines ran on different days.** In the [control runs](benchmarks/results/omnicoder-m5-pro-v3/report.md#control-points), the machine processed prompts up to 10.7% faster than on the day of the llama.cpp values. Part of LWIE's lead here may come from that.

![Prefill speed with MTP off. At 110K, LWIE 0.5.0-alpha reached 945.58 tokens/s and llama.cpp reached 555.23 tokens/s.](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/04-single-request-prefill-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/04-single-request-prefill-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v3/report.md#single-request-prefill) · [Full size](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/04-single-request-prefill-mtp-off.png)

![Prefill speed with MTP on. At 110K, LWIE 0.5.0-alpha reached 853.64 tokens/s and llama.cpp reached 502.94 tokens/s.](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/04-single-request-prefill-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/04-single-request-prefill-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v3/report.md#single-request-prefill) · [Full size](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/04-single-request-prefill-mtp-on.png)

### Generation speed

Generation starts at the first output token. Each response contributes 1,023 intervals between tokens.

![Generation speed with MTP off. At 110K, LWIE 0.5.0-alpha reached 22.41 tokens/s and llama.cpp reached 19.67 tokens/s.](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/01-single-request-generation-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/01-single-request-generation-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v3/report.md#single-request-generation) · [Full size](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/01-single-request-generation-mtp-off.png)

![Generation speed with MTP on. At 110K, LWIE 0.5.0-alpha reached 54.10 tokens/s and llama.cpp reached 41.30 tokens/s.](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/01-single-request-generation-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/01-single-request-generation-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v3/report.md#single-request-generation) · [Full size](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/01-single-request-generation-mtp-on.png)

### Full-request speedup

Both charts use **stock llama.cpp with MTP off as 1×** at each prompt length. Divide that reference time by each engine's full request time. At 110K with MTP on, LWIE took 147.773 s and llama.cpp took 243.484 s.

**The two engines ran on different days.** In the [control runs](benchmarks/results/omnicoder-m5-pro-v3/report.md#control-points), the machine processed requests in up to 6.5% less time than on the day of the llama.cpp values. Part of LWIE's lead here may come from that.

![Full-request speedup with MTP off. At 110K, LWIE 0.5.0-alpha reached 1.54× and llama.cpp reached 1.00×.](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/03-full-request-speedup-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/03-full-request-speedup-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v3/report.md#full-request-speedup) · [Full size](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/03-full-request-speedup-mtp-off.png)

![Full-request speedup with MTP on. At 110K, LWIE 0.5.0-alpha reached 1.69× and llama.cpp reached 1.03×.](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/03-full-request-speedup-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/03-full-request-speedup-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v3/report.md#full-request-speedup) · [Full size](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/03-full-request-speedup-mtp-on.png)

### Progress since v0.0.1

Both versions run as an application loads them, without options. v0.0.1 did not draft tokens by default, and 0.5.0-alpha does when it finds a prediction head. In the same rounds, the full request time changed by -60.9% at 10K and -22.5% at 100K. [Same rounds](benchmarks/results/omnicoder-m5-pro-v3/report.md#same-rounds) · [Every length and setting](benchmarks/results/omnicoder-m5-pro-v3/report.md#compared-with-v001)

The charts take v0.0.1 from its published study. The machine changed since then, so part of the gain in requests per hour may come from that.

![Generation of each version. At 110K, LWIE 0.5.0-alpha reached 68.30 tokens/s and LWIE 0.0.1 reached 22.04 tokens/s.](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/compare-default-generation.png)

Generation · [CSV](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/compare-default-generation.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v3/report.md#compared-with-v001) · [Full size](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/compare-default-generation.png)

![Completed requests per hour of each version. At 110K, LWIE 0.5.0-alpha reached 27.49 completed requests/hour and LWIE 0.0.1 reached 20.42 completed requests/hour.](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/compare-default-request.png)

Completed requests per hour · [CSV](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/compare-default-request.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v3/report.md#compared-with-v001) · [Full size](benchmarks/results/omnicoder-m5-pro-v3/data/results/figures/first/compare-default-request.png)

### Benchmark data and reproduction

The [0.5.0-alpha report](benchmarks/results/omnicoder-m5-pro-v3/report.md) covers first use and reset, [two 50K requests](benchmarks/results/omnicoder-m5-pro-v3/report.md#single-vs-parallel), [parallel prefill](benchmarks/results/omnicoder-m5-pro-v3/report.md#parallel-prefill), [requests per hour](benchmarks/results/omnicoder-m5-pro-v3/report.md#end-to-end-throughput), [scaling](benchmarks/results/omnicoder-m5-pro-v3/report.md#scalability), [memory efficiency](benchmarks/results/omnicoder-m5-pro-v3/report.md#memory-efficiency), [MTP acceptance](benchmarks/results/omnicoder-m5-pro-v3/report.md#mtp-acceptance), [output parity](benchmarks/results/omnicoder-m5-pro-v3/report.md#output-parity) and the [comparison with v0.0.1](benchmarks/results/omnicoder-m5-pro-v3/report.md#compared-with-v001). The [v0.0.1 report](benchmarks/results/omnicoder-m5-pro-v2/report.md) holds the source of the llama.cpp values.

[Measurement method](benchmarks/results/omnicoder-m5-pro-v3/method.md) · [Offline reproduction](benchmarks/results/omnicoder-m5-pro-v3/reproduce.md#rebuild-the-figures-offline) · [Evidence and checksums](benchmarks/results/omnicoder-m5-pro-v3/report.md#evidence)

<details>
<summary>Source runs and evidence archives</summary>

| Study | Settings | Runs (gzip) | Results |
| --- | --- | --- | --- |
| Single request | [Manifest](benchmarks/results/omnicoder-m5-pro-v3/data/evidence/m5-omnicoder-v3/experiment.json) | [JSONL](benchmarks/results/omnicoder-m5-pro-v3/data/evidence/m5-omnicoder-v3/runs.jsonl.gz) | [Summary](benchmarks/results/omnicoder-m5-pro-v3/data/results/summary.json) |
| Single request · ordinary load | [Manifest](benchmarks/results/omnicoder-m5-pro-v3/data/evidence/m5-omnicoder-v3-served/experiment.json) | [JSONL](benchmarks/results/omnicoder-m5-pro-v3/data/evidence/m5-omnicoder-v3-served/runs.jsonl.gz) | [Summary](benchmarks/results/omnicoder-m5-pro-v3/data/results/summary.json) |
| 50K · 1 or 2 requests | [Manifest](benchmarks/results/omnicoder-m5-pro-v3/data/evidence/m5-omnicoder-v3-parallel-51200/experiment.json) | [JSONL](benchmarks/results/omnicoder-m5-pro-v3/data/evidence/m5-omnicoder-v3-parallel-51200/runs.jsonl.gz) | [Summary](benchmarks/results/omnicoder-m5-pro-v3/data/results/summary.json) |
| 10K · 1 to 8 requests | [Manifest](benchmarks/results/omnicoder-m5-pro-v3/data/evidence/m5-omnicoder-v3-scaling-12288/experiment.json) | [JSONL](benchmarks/results/omnicoder-m5-pro-v3/data/evidence/m5-omnicoder-v3-scaling-12288/runs.jsonl.gz) | [Summary](benchmarks/results/omnicoder-m5-pro-v3/data/results/summary.json) |

- LWIE 0.5.0-alpha · [Archive index](benchmarks/results/omnicoder-m5-pro-v3/data/evidence/volumes.json) · [Checksums](benchmarks/results/omnicoder-m5-pro-v3/data/SHA256SUMS)
- llama.cpp and LWIE 0.0.1 · [Single requests](benchmarks/results/omnicoder-m5-pro-v2/data/SHA256SUMS) · [Parallel requests](benchmarks/results/omnicoder-m5-pro-v2/parallel-data/SHA256SUMS)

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
