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
