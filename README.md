<p align="center">
  <img src="docs/assets/little-whale-logo.png" width="128" height="128" alt="Little Whale">
</p>

# Little Whale Inference Engine (LWIE)

**Less time to the first token. More tokens per second.**

LWIE, pronounced *Louie*, is a native inference engine specialized for each combination of model architecture and hardware. At load time, the module arranges the model weights for the selected GPU. Each subsequent request reuses that layout.

During prompt processing, a block of tokens shares the cost of staging the weights. During generation, the module keeps state on the GPU and combines operations to reduce memory traffic. See [how Qwen3.5 runs on Apple M5 Pro](docs/architecture/qwen35-metal.md) for the execution paths, trade-offs and evidence.

**Development · 0.50.0-alpha.** [Build, install and verify LWIE on a Mac](docs/install.md). Try the [Rust SDK](sdk/README.md) on Apple M5 Pro. Explore the [design](docs/README.md) or the [contributor guide](DEVELOPMENT.md).

## Performance

**LWIE 0.41.0-alpha and llama.cpp, side by side.** OmniCoder-9B Q8_0 on a Mac mini with Apple M5 Pro and 24 GiB · coding prompts of 10K to 110K tokens, 1,024 output tokens · first request after loading · two rounds on 2026-12-26, [High Power mode, fan at its maximum](benchmarks/results/omnicoder-m5-pro-v4/method.md#starting-condition)

[Full report](benchmarks/results/omnicoder-m5-pro-v4/report.md) · [Method](benchmarks/results/omnicoder-m5-pro-v4/method.md) · [Reproduction](benchmarks/results/omnicoder-m5-pro-v4/reproduce.md) · [LWIE a79cfe8e](https://github.com/ddonofrio/lwie/commit/a79cfe8ef981fc4ce3e425ed109cb03406009fd1) · [llama.cpp 7b923e60](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf)

**One request, seconds to complete.** MTP is multi-token prediction with four drafts. The default load of LWIE chooses its draft depth.

| Prompt | llama.cpp | LWIE | llama.cpp · MTP | LWIE · MTP | LWIE · default load |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10K | 43.17 | 39.40 | 23.39 | 18.88 | 15.62 |
| 50K | 103.09 | 78.05 | 86.74 | 55.14 | 51.44 |
| 110K | 245.72 | 161.49 | 239.31 | 147.09 | 130.79 |

**Several 10K requests at once**, in the benchmark driver. With MTP, LWIE chooses its draft depth here and llama.cpp uses four drafts, the only depth measured. The LWIE service answers one request at a time.

| Requests | llama.cpp | LWIE | llama.cpp · MTP | LWIE · MTP |
| --- | ---: | ---: | ---: | ---: |
| 2 · all complete (s) | 57.75 | 48.20 | 38.75 | 31.12 |
| 4 · all complete (s) | 81.02 | 69.06 | 74.56 | 61.09 |
| 8 · all complete (s) | 128.08 | 119.26 | 123.04 | 121.15 |
| 2 · generation (tokens/s) | 52.67 | 60.13 | 112.81 | 120.91 |
| 4 · generation (tokens/s) | 94.29 | 100.34 | 122.53 | 125.23 |
| 8 · generation (tokens/s) | 154.53 | 131.02 | 199.20 | 127.45 |

With MTP, the total generation of LWIE stays between 121 and 127 tokens/s from one to eight requests, and llama.cpp's grows to 199.20. llama.cpp also generates faster with eight requests and MTP off, and on [prose with MTP](benchmarks/results/omnicoder-m5-pro-v4/report.md#side-by-side): 40.30 against 37.26 tokens/s. The coding prompt accepts nearly every draft. Rounds differ by up to 2.9%, so read a smaller difference, such as the time of eight requests or the generation of four with MTP, as level.

### Prefill speed

![Prefill speed with MTP off. At 110K, llama.cpp reached 565.68 tokens/s and LWIE 0.41.0-alpha reached 949.80 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/04-single-request-prefill-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/04-single-request-prefill-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#single-request-prefill)

![Prefill speed with MTP on. At 110K, llama.cpp reached 511.92 tokens/s and LWIE 0.41.0-alpha reached 858.08 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/04-single-request-prefill-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/04-single-request-prefill-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#single-request-prefill)

### Generation speed

![Generation speed with MTP off. At 110K, llama.cpp reached 19.96 tokens/s and LWIE 0.41.0-alpha reached 22.40 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/01-single-request-generation-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/01-single-request-generation-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#single-request-generation)

![Generation speed with MTP on. At 110K, llama.cpp reached 41.88 tokens/s and LWIE 0.41.0-alpha reached 54.15 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/01-single-request-generation-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/01-single-request-generation-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#single-request-generation)

### Full-request speedup

Stock llama.cpp with MTP off is 1× at each prompt length.

![Full-request speedup with MTP off. At 110K, llama.cpp reached 1.00× and LWIE 0.41.0-alpha reached 1.52×.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/03-full-request-speedup-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/03-full-request-speedup-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#full-request-speedup)

![Full-request speedup with MTP on. At 110K, llama.cpp reached 1.03× and LWIE 0.41.0-alpha reached 1.67×.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/03-full-request-speedup-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/03-full-request-speedup-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#full-request-speedup)

### Several requests at once

![Total generation of one to eight 10K requests with MTP off. With eight, LWIE 131.02 and llama.cpp 154.53 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/07-scalability-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/07-scalability-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#scalability)

![Total generation of one to eight 10K requests with MTP on. With eight, LWIE 127.45 and llama.cpp 199.20 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/07-scalability-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/07-scalability-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#scalability)

### Memory

LWIE holds 0.4 to 0.7 GiB more wired memory while one request generates. It keeps the token table there, and llama.cpp reads it from the file, outside this measure.

![Memory while generating. At 10K with MTP off, LWIE 13.26 and llama.cpp 12.58 GiB.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/memory.png)

One request · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#memory)

Every other speed figure in this repository is [being measured again](benchmarks/results/README.md#speed-is-being-measured-again).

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
