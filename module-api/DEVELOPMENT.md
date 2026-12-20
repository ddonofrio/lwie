# Developing the native interface

Follow the [project workflow](../DEVELOPMENT.md). Run `cargo test -p lwie-module-api`. The [fixture](tests/lifetime.rs) exercises the actual exported function with synthetic IDs. Extend it for each changed lifetime or error contract.

Keep raw ownership and pointer checks in the boundary crate. Review every unsafe operation against the frame lifetime. Give a revised binary layout a distinct exported symbol and update the host and module together. Keep the executable loop in each module.
