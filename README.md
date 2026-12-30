<p align="center">
  <img src="docs/assets/little-whale-logo.png" width="128" height="128" alt="Little Whale">
</p>

# Little Whale Inference Engine (LWIE)

**Less time to the first token. More tokens per second.**

LWIE, pronounced *Louie*, is a native inference engine specialized for each combination of model architecture and hardware. At load time, the module arranges the model weights for the selected GPU. Each subsequent request reuses that layout.

During prompt processing, a block of tokens shares the cost of staging the weights. During generation, the module keeps state on the GPU and combines operations to reduce memory traffic. See [how Qwen3.5 runs on Apple M5 Pro](docs/architecture/qwen35-metal.md) for the execution paths, trade-offs and evidence.

**Beta · 0.59.3-beta.** [Build, install and verify LWIE on a Mac](docs/install.md). Try the [Rust SDK](sdk/README.md) on Apple M5 Pro. Explore the [design](docs/README.md) or the [contributor guide](DEVELOPMENT.md).

## Performance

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
| [fan](fan/README.md) | Holding the fan at its maximum while the model works |
| [benchmarks](benchmarks/README.md) | Recording and reproducing matched measurements |
| [Checks](scripts/README.md) | Verifying a change locally |
| [Review template](.github/PULL_REQUEST_TEMPLATE.md) | Preparing a pull request |

LWIE is distributed under the [GNU Affero General Public License, version 3](LICENSE).
