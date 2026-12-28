<p align="center">
  <img src="docs/assets/little-whale-logo.png" width="128" height="128" alt="Little Whale">
</p>

# Little Whale Inference Engine (LWIE)

**Less time to the first token. More tokens per second.**

LWIE, pronounced *Louie*, is a native inference engine specialized for each combination of model architecture and hardware. At load time, the module arranges the model weights for the selected GPU. Each subsequent request reuses that layout.

During prompt processing, a block of tokens shares the cost of staging the weights. During generation, the module keeps state on the GPU and combines operations to reduce memory traffic. See [how Qwen3.5 runs on Apple M5 Pro](docs/architecture/qwen35-metal.md) for the execution paths, trade-offs and evidence.

**Development · 0.58.20-alpha.** [Build, install and verify LWIE on a Mac](docs/install.md). Try the [Rust SDK](sdk/README.md) on Apple M5 Pro. Explore the [design](docs/README.md) or the [contributor guide](DEVELOPMENT.md).

## Performance

### OmniCoder-9B beside llama.cpp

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
| 2 · all complete (s) | 57.75 | 47.84 | 38.75 | 30.98 |
| 4 · all complete (s) | 81.02 | 69.20 | 74.56 | 60.88 |
| 8 · all complete (s) | 128.08 | 108.05 | 123.04 | 91.23 |
| 2 · generation (tokens/s) | 52.67 | 60.63 | 112.81 | 121.28 |
| 4 · generation (tokens/s) | 94.29 | 99.83 | 122.53 | 125.40 |
| 8 · generation (tokens/s) | 154.53 | 159.08 | 199.20 | 236.36 |

LWIE 0.49.0-alpha gives the rows of several requests, measured on 2026-12-27 and 2026-12-28, and 0.41.0-alpha the others. llama.cpp generates faster on [prose with MTP](benchmarks/results/omnicoder-m5-pro-v4/report.md#side-by-side): 40.30 against 37.26 tokens/s. The coding prompt accepts nearly every draft. Rounds differ by up to 2.9%, so read a smaller difference, such as the generation of four requests with MTP or of eight without it, as level.

#### Prefill speed

![Prefill speed with MTP off. At 110K, llama.cpp reached 565.68 tokens/s and LWIE 0.41.0-alpha reached 949.80 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/04-single-request-prefill-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/04-single-request-prefill-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#single-request-prefill)

![Prefill speed with MTP on. At 110K, llama.cpp reached 511.92 tokens/s and LWIE 0.41.0-alpha reached 858.08 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/04-single-request-prefill-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/04-single-request-prefill-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#single-request-prefill)

#### Generation speed

![Generation speed with MTP off. At 110K, llama.cpp reached 19.96 tokens/s and LWIE 0.41.0-alpha reached 22.40 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/01-single-request-generation-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/01-single-request-generation-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#single-request-generation)

![Generation speed with MTP on. At 110K, llama.cpp reached 41.88 tokens/s and LWIE 0.41.0-alpha reached 54.15 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/01-single-request-generation-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/01-single-request-generation-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#single-request-generation)

#### Full-request speedup

Stock llama.cpp with MTP off is 1× at each prompt length.

![Full-request speedup with MTP off. At 110K, llama.cpp reached 1.00× and LWIE 0.41.0-alpha reached 1.52×.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/03-full-request-speedup-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/03-full-request-speedup-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#full-request-speedup)

![Full-request speedup with MTP on. At 110K, llama.cpp reached 1.03× and LWIE 0.41.0-alpha reached 1.67×.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/03-full-request-speedup-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/03-full-request-speedup-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#full-request-speedup)

#### Several requests at once

![Total generation of one to eight 10K requests with MTP off. With eight, LWIE 159.08 and llama.cpp 154.53 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/07-scalability-mtp-off.png)

MTP off · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/07-scalability-mtp-off.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#scalability)

![Total generation of one to eight 10K requests with MTP on. With eight, LWIE 236.36 and llama.cpp 199.20 tokens/s.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/07-scalability-mtp-on.png)

MTP on · [CSV](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/first/07-scalability-mtp-on.csv) · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#scalability)

#### Memory

LWIE holds 0.4 to 0.7 GiB more wired memory while one request generates. It keeps the token table there, and llama.cpp reads it from the file, outside this measure.

![Memory while generating. At 10K with MTP off, LWIE 13.26 and llama.cpp 12.58 GiB.](benchmarks/results/omnicoder-m5-pro-v4/data/results/figures/memory.png)

One request · [Report](benchmarks/results/omnicoder-m5-pro-v4/report.md#memory)

### Qwen4-35B-A3B beside Splash

**LWIE 0.58.1-alpha and Splash 1.9.1, side by side.** Qwen4-35B-A3B UD-IQ4_XS on the same Mac mini · default settings of LWIE and the launch of Splash · 1,024 output tokens, one request at a time · median of 8 replies in four processes of each engine, 4 from 32,000 tokens on · 2026-12-28, fan at its maximum

[Full report](benchmarks/results/qwen4-beside-splash/report.md) · [Method](benchmarks/qwen4-comparison.md#the-short-plan-with-the-default-settings) · [Reproduction](benchmarks/qwen4-comparison.md#run-it) · [LWIE 8db3e809](https://github.com/ddonofrio/lwie/tree/8db3e809c767b1adf7c0e154cfa79a65cb3ce1a5) · [Splash 4250b866](https://github.com/incoai/splash/tree/4250b8664936b2cfb21d556bea517c9dfe1961a8)

**Each cell gives Splash / LWIE.** Memory is the peak of the process.

| Prompt | Generation (tokens/s) | First token (s) | Whole request (s) | Memory (GB) |
| --- | ---: | ---: | ---: | ---: |
| Short · code | 106.4 / 157.4 | 0.51 / 0.14 | 10.11 / 6.62 | 18.02 / 18.82 |
| Short · new code | 118.3 / 188.2 | 0.52 / 0.11 | 9.15 / 5.55 | 17.98 / 18.82 |
| Short · prose | 103.6 / 134.2 | 0.35 / 0.12 | 10.19 / 7.74 | 17.88 / 18.83 |
| Short · new prose | 104.5 / 149.7 | 0.51 / 0.11 | 10.28 / 6.95 | 17.86 / 18.83 |
| 4,000 tokens | 125.4 / 182.2 | 1.51 / 1.47 | 9.66 / 7.10 | 17.95 / 18.84 |
| 32,000 tokens | 115.4 / 151.3 | 11.80 / 11.32 | 20.66 / 18.06 | 18.12 / 19.11 |
| 100,000 tokens | 112.1 / 129.2 | 37.12 / 36.94 | 46.19 / 44.86 | 18.85 / 19.24 |
| 129,000 tokens | 106.4 / 129.6 | 48.94 / 48.28 | 58.89 / 56.12 | 19.30 / 19.24 |

- **Splash uses less memory.** The process of LWIE peaks 0.39 to 0.99 GB higher up to 100,000 tokens, and 0.06 GB lower at 129,000. [The defaults since then](benchmarks/results/qwen4-memory/README.md#below-splashs-at-every-length) keep it 0.15 to 0.35 GB lower from short prompts to 129,000 tokens, for 0.6% to 4.7% less generation speed and a first token 0.03 to 0.07 s later on short prompts. LWIE also held 0.71 to 1.58 GB more [wired memory](benchmarks/results/qwen4-beside-splash/report.md#memory), and those defaults leave 0.22 to 0.44 GB.
- **Level:** the first token at 4,000 and 100,000 tokens, and generation at 100,000 and 129,000, where the processes of both engines overlap.
- **Second turn of a conversation:** the first token takes 0.10 s in LWIE and 0.25 s in Splash after 32,000 tokens. After 4,000 it takes 0.10 and 0.21 s, but one of eight replies of LWIE took 0.49 s, so that point is level. [LWIE 0.58.2-alpha](https://github.com/ddonofrio/lwie/commit/834964f18e8603a1e7fc1b2a5b370a2e8ca56f46) gave these two.
- **A text written again with a change:** LWIE generates 418 to 479 tokens/s and Splash 194 to 224. [All points](benchmarks/results/qwen4-beside-splash/report.md#side-by-side).
- **A short series, which decides no acceptance.** Fidelity was not scored on this build. [The build scored before](benchmarks/results/qwen4-m5-pro/README.md) reached the mark, 98% of Splash's agreement with itself, and by the code nothing turned on since changes the bits of the model.

#### Generation

![Generation. On the short code prompt, Splash 106.4 and LWIE 157.4 tokens/s.](benchmarks/results/qwen4-beside-splash/charts/generation-short-sampled.png)

Short prompts, sampling of Splash's launch · [CSV](benchmarks/results/qwen4-beside-splash/charts/generation-short-sampled.csv) · [Report](benchmarks/results/qwen4-beside-splash/report.md#generation)

![Generation. At 32,000 tokens, Splash 115.4 and LWIE 151.3 tokens/s.](benchmarks/results/qwen4-beside-splash/charts/generation-length-long.png)

4,000 to 129,000 tokens, temperature 0 · [CSV](benchmarks/results/qwen4-beside-splash/charts/generation-length-long.csv) · [Report](benchmarks/results/qwen4-beside-splash/report.md#generation)

#### First token

![First token. On the short code prompt, Splash 0.51 and LWIE 0.14 s.](benchmarks/results/qwen4-beside-splash/charts/first-token-short-sampled.png)

Short prompts, sampling of Splash's launch · [CSV](benchmarks/results/qwen4-beside-splash/charts/first-token-short-sampled.csv) · [Report](benchmarks/results/qwen4-beside-splash/report.md#first-token)

![First token. At 32,000 tokens, Splash 11.80 and LWIE 11.32 s.](benchmarks/results/qwen4-beside-splash/charts/first-token-length-long.png)

4,000 to 129,000 tokens, temperature 0 · [CSV](benchmarks/results/qwen4-beside-splash/charts/first-token-length-long.csv) · [Report](benchmarks/results/qwen4-beside-splash/report.md#first-token)

#### Whole request

![Whole request. On the short code prompt, Splash 10.11 and LWIE 6.62 s.](benchmarks/results/qwen4-beside-splash/charts/request-short-sampled.png)

Short prompts, sampling of Splash's launch · [CSV](benchmarks/results/qwen4-beside-splash/charts/request-short-sampled.csv) · [Report](benchmarks/results/qwen4-beside-splash/report.md#whole-request)

![Whole request. At 32,000 tokens, Splash 20.66 and LWIE 18.06 s.](benchmarks/results/qwen4-beside-splash/charts/request-length-long.png)

4,000 to 129,000 tokens, temperature 0 · [CSV](benchmarks/results/qwen4-beside-splash/charts/request-length-long.csv) · [Report](benchmarks/results/qwen4-beside-splash/report.md#whole-request)

#### Memory of the process

![Memory of the process. On the short code prompt, Splash 18.02 and LWIE 18.82 GB.](benchmarks/results/qwen4-beside-splash/charts/memory-short-sampled.png)

Short prompts, sampling of Splash's launch · [CSV](benchmarks/results/qwen4-beside-splash/charts/memory-short-sampled.csv) · [Report](benchmarks/results/qwen4-beside-splash/report.md#memory)

![Memory of the process. At 32,000 tokens, Splash 18.12 and LWIE 19.11 GB.](benchmarks/results/qwen4-beside-splash/charts/memory-length-long.png)

4,000 to 129,000 tokens, temperature 0 · [CSV](benchmarks/results/qwen4-beside-splash/charts/memory-length-long.csv) · [Report](benchmarks/results/qwen4-beside-splash/report.md#memory)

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
