# Developing the daemon

Read the [service guide](README.md) and [repository workflow](../DEVELOPMENT.md). Keep the native engine on its owner thread. Hand it a complete request once. Keep HTTP, access policy, scheduling and terminal control in this component. Check permission before reading model state or opening a stream.

Run `cargo test -p lwied` and `./scripts/check`. The [integration suite](../scripts/service_test.py) uses a private directory, a random loopback port and an explicit fixture library. Check authentication, reload and persistence, startup ownership, model replacement, disconnects, split UTF-8, usage, finishing and shutdown.

Run the real local client on the supported device separately. Match inputs, token IDs, bytes and timings against the [module criteria](../modules/DEVELOPMENT.md). Record client-observed latency including serialization, queueing and transport. Report the first emitted token and subsequent generation separately.
