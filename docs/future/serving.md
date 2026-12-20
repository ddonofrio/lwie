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
