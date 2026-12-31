# Reproducible benchmarks

Use [the module research method](../modules/research.md) to define a testable hypothesis and its falsifier, and record it in the [investigation journal](../.agents/investigations/README.md) before the first run. The external runner owns ordering, clocks, validation and reporting. An adapter measures the engine. Read the [development guide](DEVELOPMENT.md) before changing the protocol.

**Time engines on a Mac only with the [steady testbed](steady.md).** It holds the fan at its maximum, records the GPU clock and refuses the runs that slowed down.

## Measured results

**The three comparisons of the beta are complete.** Read the closed reports of [Qwen3.5 beside llama.cpp](results/omnicoder-m5-pro-v6/report.md), [Qwen3.5 beside oMLX](results/omnicoder-omlx-m5-pro/report.md) and [Qwen4 beside Splash](results/qwen4-beside-splash-v2/report.md). [Other speeds are provisional](results/README.md#which-speeds-are-final), unless their page says that they were measured on the steady testbed. The [results index](results/README.md) links the studies and their evidence.

The two OmniCoder-9B Q8_0 studies, [v0.0.1](results/omnicoder-m5-pro-v2/README.md) and [0.5.0-alpha](results/omnicoder-m5-pro-v3/README.md), keep their raw data, methods, programs, output checks and memory.

## Reproduce the supplied example

Use Python 3.13. Install dependencies once. Run the remaining commands offline from the project root.

```sh
python3.13 -m venv benchmarks/.venv
. benchmarks/.venv/bin/activate
python -m pip install -r benchmarks/requirements.txt
python benchmarks/benchmark.py fixture
python benchmarks/benchmark.py validate offline-v1
python benchmarks/benchmark.py aggregate offline-v1
python benchmarks/benchmark.py plot offline-v1 --synthetic
```

The [fixture](fixtures/offline-v1.tar.gz) and its [SHA-256](fixtures/offline-v1.tar.sha256) cover 262 synthetic visits, two candidate revisions and deliberate gaps. Every image carries a synthetic label. Use the resulting files to check the workflow. Use measured bundles for performance claims.

## Execute a local protocol

Use `python benchmarks/benchmark.py matrix` for standard case skeletons, or pass `--subset sweep`, `parallel`, `scaling`, `mtp` or `history`. Set the exact ordered cases and lane files in a reviewed local manifest. The fixture's `experiment.json` illustrates every field. Choose a new ID, set `synthetic` to `false`, select `CLOCK_MONOTONIC`, set actual engine identities and commands, and supply pinned input and reference files under `inputs/`. Place a copy of the figure specification beside the manifest. Review each absolute executable path and argument before running. The runner executes these commands with your permissions.

```sh
python benchmarks/benchmark.py run experiment.json
python benchmarks/benchmark.py validate EXPERIMENT_ID
python benchmarks/benchmark.py aggregate EXPERIMENT_ID
python benchmarks/benchmark.py plot EXPERIMENT_ID
python benchmarks/benchmark.py all experiment.json
```

`all` runs the full sequence. Repeat `run` with the identical manifest to resume a stopped process. `recover EXPERIMENT_ID` reconciles pending markers offline. A failed control stops the schedule. Fix the protocol under a fresh child ID. Record a correction using `decide EXPERIMENT_ID RUN_ID RULE REASON`. Use `reinstate` as the rule to restore a reviewed observation.

Use `--root DIRECTORY` before the command to select another experiment store. Each ID owns a frozen manifest, `manifest.sha256`, inputs, evidence, ledger, regenerated `summary.json` and `figures/`. Find summary entries under `index/`. Pass multiple IDs to `plot` for compatible history under the first bundle's `history/`. Choose `--view through-first` or `--view occupied` for alternate endpoints. Review the coverage files and retain shareable results in a versioned release directory before linking public claims.

## What a case measures

The [standard matrix](tools/matrix.py) contains 65 configurations. The context sweep uses 10,000 to 110,000 input IDs in increments of 10,000. The parallel case uses two independent 50,000-token prompts. Scaling uses one, two, four and eight simultaneous 10,000-token requests. Draft diagnostics compare code, prose and conversation. History adds one earlier build to the 100,000-token case. Reuse shared cases once. Keep the 131,072-token per-sequence capacity, actual occupancy and prompt length distinct.

The default request emits 1,024 tokens. Its generation rate covers 1,023 intervals. Concurrent rates use a common start and end across lanes. The first visit uses a ready model. The second includes native reset. [Metric definitions](tools/metrics.py) distinguish pure prefill, input through the first token, generation and complete delivery.

## Evidence contract

Freeze the [experiment](schemas/experiment-v1.json) before launch. The [run schema](schemas/run-v1.json) records each visit and the raw per-request boundaries. Store elapsed times as integer nanoseconds and memory as bytes. Use null plus a reason for unavailable measurements. Keep raw experiments in `benchmarks/experiments/` on the measurement host.

### Follow an attempt

Each process owns two UUIDs. The [ledger](tools/ledger.py) writes each start under `evidence/<run_id>/start.json` before launch. The terminal line in `runs.jsonl` pins the manifest, visit, diagnostics and file digests. [Artifacts](tools/artifacts.py) holds the canonical JSON, the digests and the durable writes that the ledger, the validator and the plots share. The [offline validator](tools/validate.py) replays the output and recomputes the record. The [ledger tests](tests/test_ledger.py) exercise these examples.

| Event | Preserved result |
| --- | --- |
| All lanes return their pinned IDs and bytes | `completed` and the raw observation |
| A token differs | `mismatch` and the first differing offset with expected and observed neighbors |
| A lane reaches its stop token early | `partial` and actual output counts |
| The process exits with an error or exceeds its deadline | `failed` or `timeout` and available diagnostics |
| A start survives an interruption | `interrupted` on recovery, exactly once |
| The device supports one sequence and the case requests two | `unsupported` with the predeclared limit for both visits |
| A sensor verifies a declared exclusion | A linked `decisions.jsonl` entry references the original run ID and rule. Another linked decision can reinstate it. |

The [figure specification](schemas/figures-v1.json) fixes names, units, filters, panels and the reference arm. The [synthetic generator](tools/fixture.py) creates artificial observations with identifiable revisions for offline tests.

### Compare matched rounds

The [analysis](tools/aggregate.py) checks the A/A range, both dispatch modes, warm-ups and every expected arm in each numbered round. A paired reduction requires complete, validated rounds. Each resample draws whole rounds with replacement using the frozen seed. Report the 2.5th and 97.5th percentiles of the resampled statistic. Use the paired latency ratio for speedup. Report the median of per-trial observations and pool the actual counts for draft acceptance.

The noise estimate takes the largest arm range and maximum deviation of paired savings from their median. A comparison qualifies only with a repeated direction, noise within budget and noise at most one fifth of the effect. Keep inconclusive observations in tables. The [plotter](tools/plot.py) writes separate first and reset directories, CSVs containing each point's run IDs, and a coverage file per figure. The history view orders builds by UTC revision date. The synthetic and measured paths use distinct input checks.

## Native adapters

Use a stock llama.cpp checkout at `7b923e60af99239b876f33c192b736623ab573cf` for the tested extended batch API. Build its shared libraries using the stock CMake configuration and Metal on Apple silicon. Keep an isolated output directory for each build. Set `LLAMA_SRC` and `LLAMA_LIB` to the checkout and its directory of built shared libraries.

```sh
mkdir -p .build
benchmarks/adapters/build-llama.sh "$LLAMA_SRC" "$LLAMA_LIB" .build/stock-adapter
cargo build --release --locked -p lwie-module-qwen35 -p lwie --example benchmark --lib
```

[The stock executable](adapters/llama.cpp) accepts equal-length greedy lanes, a shared context with one sequence per lane, FP16 K/V, Flash Attention and GPU offload. Pin the executable and all linked engine libraries. Use the adapter name `llama` and options `{"gpu_layers":999,"flash_attention":true}`. Prompt timing ends after synchronization on the final logits. The first output includes the greedy sampler and detokenization.

[The Rust executable](../sdk/examples/benchmark.rs) runs the public SDK with the native library as the first entry in `libraries`. Use adapter name `lwie`. Pin all module options except the case's context capacity. `mtp_head` follows the module default, so the default arm drafts tokens when the head is beside the model. Such an arm declares `lookup` true and `speculation` `adaptive` in the configuration. An arm of plain steps pins `mtp_head` to `off`. Set the default check case to compare automatic settings with explicitly supplied values. The [Metal prompt interval](../modules/apple-m5-pro/qwen3.5/plugin/README.md#native-measurements) includes the fused vocabulary selection. Capture the different prompt endpoints and batching policies in `declared_differences`. The configuration's host batch, microbatch and thread controls apply to stock llama.cpp. LWIE records its module-controlled dispatch in `observed.dispatch` and the selected options in `observed.settings`.

Both adapters use pretokenized input, a greedy sampler, the named model profile, a fixed seed, `{"temperature":0.0}`, and `eog-or-budget` stopping. For MTP, follow the [verified OmniCoder and Qwen3.5 file layout](omnicoder-mtp.md). Require a draft-capable adapter and recorded verification steps for an enabled series. The [MTP build and settings](omnicoder-mtp.md#measure-four-token-proposals) enable the separate four-draft path. The current public LWIE adapter supports one sequence. Use the module's actual parallel limits before reserving memory. The runner records process RSS for both engines and the Metal allocator separately where available. Stock llama.cpp measures the process directly. LWIE measures the public library path. Use the common `loaded` scope for this comparison and a distinct experiment for client timing.

## Fidelity to Splash on Qwen4

[The protocol](qwen4-fidelity.md) defines when LWIE agrees with Splash at 98%, how to capture the reference and how another engine writes a comparable dump. [fidelity.py](fidelity.py) prepares the texts, runs the capture and compares. [reference_check.py](reference_check.py) runs the [scalar reference](../modules/apple-m5-pro/qwen4/compute/REFERENCE.md) on the same texts and scores it, with the [first result](results/qwen4-reference/README.md).

## Compare Qwen4 with Splash in one session

[The protocol](qwen4-comparison.md) alternates both engines, checks the conditions first and writes the report with its acceptance. [versus.py](tools/versus.py) runs it. The [report of 30 December 2026](results/qwen4-beside-splash-v2/report.md) comes from it.

## Draft models on Qwen4

[The protocol](qwen4-drafts.md) compares the guesses of two drafts on the same recorded text. [dflash.py](dflash.py) computes the DFlash2 draft and [drafts.py](drafts.py) counts what each pass keeps. [draft_lists.py](draft_lists.py) prepares a score of the draft's [short lists](../.agents/investigations/qwen4-62.md#score-the-lists-again). [compare_drafts.py](compare_drafts.py) compares two records of one draft, such as LWIE's kernels against dflash.py.

[The replay](qwen4-replay.md) runs the engine's speculation loop over the same records and scores a way to guess in modeled time per token.

## Embedding measurements

[embeddings.py](embeddings.py) needs only the Python standard library and a running daemon with [embeddings enabled](../daemon/README.md#embeddings) and local authentication off. Prepare each input as a JSON array of token IDs. Run the [SDK example](../sdk/examples/embeddings.rs) first, with no other model loaded. It reads one job from stdin with `library`, `model`, `context_capacity`, `input_files`, `visits` and `output_tokens`, and reports time, Metal allocation, repeatability and the greedy IDs before and after.

```sh
cargo run --release --locked -p lwie --example embeddings < job.json > sdk.jsonl
python3 benchmarks/embeddings.py agree --sdk sdk.jsonl --reference http://127.0.0.1:8090 ids-16.json ids-512.json
python3 benchmarks/embeddings.py load --interval 1 prompt-10000.json ids-512.json
```

For `--reference`, serve the same GGUF with the pinned stock `llama-server`, started with `--embeddings --pooling last --port 8090`, a context that holds the largest input, and a batch and microbatch of the same size. `agree` reports the cosine similarity, the largest absolute difference and the request times. Give `--lwie ''` before `agree` to compare the SDK output with the reference while only the reference is loaded. Use that form when the Mac cannot hold both models, and take speed figures from a run with one service at a time. `load` reports generation with and without embedding arrivals in ABBA order.

## Engineering checks

[SDK and service, 20 December 2026](results/sdk-2026-12-20/README.md) records the output checks and the memory of the standalone Metal, embedded and HTTP paths for OmniCoder at 102,400 capacity.

[Paired generation, 21 December 2026](results/paired-0.0.1/README.md) records the output checks of the first projection cache and the five-bit vocabulary screen on one native two-sequence session, and the maintainer's decision to keep both defaults.

## Power of the machine

[system_power.py](system_power.py) logs the power of the whole Mac 20 times a second without administrator rights, and compares the energy of paired Qwen4 replies. [QWEN4-57](../.agents/investigations/qwen4-57.md) is its first use.
