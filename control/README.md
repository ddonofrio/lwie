# Control a local service

The optional `service` feature in the [Rust SDK](../sdk/README.md) exposes `lwie::service::Client`. This client talks to a daemon on the same machine through a private Unix socket. The embedded `Engine` works independently. Read the [control development guide](DEVELOPMENT.md) before changing this interface.

## Configure a daemon

Use `Home::discover()?.read()?` for the on-disk configuration and `Client::local()?.config()?` for the active configuration. A live update validates the complete policy. Choose `persist = true` to save it for the next start.

```rust
use lwie::service::{Client, Result};

fn protect_inference() -> Result<()> {
    let client = Client::local()?;
    let mut policy = client.config()?;
    policy.auth.enabled = true;
    policy.auth.inference = true;
    policy.auth.models = false;
    policy.auth.management = true;
    client.configure(&policy, true)?;
    Ok(())
}
```

The operator supplies `LWIE_API_KEY` at process launch or creates a private `api.key` file with mode `600` in `~/.lwie`. Set `LWIE_HOME` to an absolute, private directory to use a separate service. A policy records permissions only. Keep the key in local credential storage.

## Model commands

Pass an absolute path and an object of settings to `client.load`. Use `status` to see the loaded model, `set` to apply session values, and `eject` with the resident profile ID to release it. `stream` delivers each event to a callback until the command completes. Returning false ends the subscription.

## Discover new modules

Use `lwie refresh` or `Client::refresh` after installing [trusted native modules](../module-api/README.md) or [model profiles](../profiles/README.md). The active model retains its library and settings. The next selection uses the updated catalog.
