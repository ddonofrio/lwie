# Serving and client applications

**Proposed.** Applications can embed the native SDK directly. For shared access, a separate daemon would link the same SDK and keep models resident between requests. A CLI and a graphical client would control that daemon.

```mermaid
flowchart LR
    CLI -->|Control| Daemon
    GUI -->|Control| Daemon
    Client -->|HTTP| Daemon
    Daemon --> SDK
    App[Embedded application] --> SDK
    SDK --> Module
    Profile[Model profile] --> SDK
```

The daemon owns admission, queues, priorities, cancellation, lifecycle and HTTP. Both clients discover supported controls and current values through the same configuration contract. A request can set its own reasoning mode. The service must demonstrate independent sessions and report queueing, time to the first emitted token and total elapsed time from the client's perspective.

The control transport, service configuration and scheduling policy remain open design choices.

## First run

**Make the first useful request easy to reproduce.** A reader arriving from a performance comparison should find the measured hardware, model, input, active settings and a shortest working example together. A single model argument should start the local service when needed, select the module and profile, and print the local address and an example request.

Proposed syntax for discussion:

```sh
lwie -m model.gguf
lwie --help
lwie -m model.gguf --help
```

Keep the familiar [llama.cpp option names](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/common/arg.cpp) where the behavior matches. Examples include `-m` for the model, `-c` for context capacity, `-n` for output length, `--temp`, `--top-k` and `--top-p`. Give module-specific controls a distinct group. Expose every configurable setting through the SDK and CLI.

## Help is part of the interface

- General help opens with the minimum invocation, typical tasks and short runnable examples.
- Model-aware help inspects metadata before weight loading. It identifies the hardware, module and profile, and groups settings by owner. For each value it shows purpose, units, accepted values, default, effective value, application scope and a working example.
- A configuration export records the resolved choices for reuse. Diagnostics name the affected option, explain its requirement and suggest a valid next command.

Accept this interface only after a fresh user can start a local session, inspect the active configuration, change one setting and reproduce a documented comparison using the built-in help. Check that help and the graphical client draw their controls from the [same SDK descriptions](../architecture/selection.md).

## Local model lookup

Resolve the argument to `-m` on the client, relative to the shell's working directory. Hand the daemon an absolute path. A path containing a directory names an exact file. For a bare filename, the exact file in the current directory wins.

Next, search local libraries including Unsloth Studio's Hugging Face cache and [LM Studio's model directory](https://lmstudio.ai/docs/cli/local-models/ls). Honor configured roots. Compare both model names and filenames at each step. Preserve spaces, hyphens, underscores and punctuation literally throughout.

1. Match the entire query exactly, including case.
2. Match the entire query ignoring case.
3. Match a literal substring, first as entered, then ignoring case.

Use the first step that produces candidates. A query for `OmniCoder 9B` can match that display name. The query `omnicoder-9b` can match the file `omnicoder-9b-q8_0.gguf` by substring. Each separator keeps its own meaning.

Collapse multiple links to the same file. One match selects that file. Several matches open an interactive choice showing the model, quantization and full path. In scripts, return the candidates and require an explicit choice. An empty result lists the searched roots and an example path.

Apply the same [compatibility checks and model lifetime](../architecture/selection.md) to each chosen file. Test shell and daemon working directories independently, including duplicate symlinks, missing files and several variants of one model.

## Visible progress and explicit release

At normal verbosity, report the matched publisher and model, library, filename and quantization. Identify a shared cache by its actual location. Show the selected device, module and profile, then progress through loading to readiness. Announce a resident match as reuse. Print the listening address once the daemon reports readiness. Show receipt, start of generation and completion for each request with elapsed time and generation rate. Keep generated text in the requesting client's stream.

A terminal client and a persistent daemon have independent lifetimes. In a session attached to a daemon, `Ctrl+C` ends the client session. Query the service for current residency and print the precise release command for the instance that remains loaded. A foreground service owned by the current invocation follows its foreground process lifetime.

Proposed commands for an example resident instance:

```sh
lwie eject omnicoder-9b
lwie stop
```

The first asks the daemon to release the selected model through the SDK. The second stops the service. Test each independently, including an idle daemon, a busy model, repeated attachment and interruption during loading.

## OpenAI client interoperability

The daemon serves a local HTTP interface. Use the [Bearer authentication scheme](https://developers.openai.com/api/reference/overview/) with a local LWIE API key. Keep credentials in protected runtime storage. Expose only authentication status in logs and configuration exports. Apply authentication before lookup, inference and stream creation when key protection is enabled.

- [List models](https://developers.openai.com/api/reference/resources/models/methods/list/) returns a list of model objects with usable identifiers.
- [Chat completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/) supplies complete responses and streaming chunks, including finish reasons and token usage.

Verify each endpoint with a real client directed at the local base URL. Exercise a valid key, missing and incorrect credentials, an unknown model, ordinary text, incremental output, cancellation and another request after disconnect. Keep service management distinct from the inference API.

## Service configuration

On startup the daemon loads local configuration. Authentication is optional. The operator controls the overall switch and key requirements independently for discovery, inference and model management. A public list and protected chat are one valid combination. The administration interface that changes policy has its own authorization.

An SDK administration client can read the effective service configuration, apply a runtime override and explicitly persist it for later starts. Validate the complete candidate before making it active. A failed validation preserves the last working settings. Key material is write-only. Keep management transport outside the native inference library.

Exercise each permission independently, verify live changes on the next request, check both persistence choices after a restart and confirm that exported settings contain only the key status.
