# Developing the CLI

Read the [CLI guide](README.md) and [repository workflow](../DEVELOPMENT.md). Keep this executable a client of [local control](../control/README.md). Resolve paths in the caller's working directory. Display setting descriptions from the loaded module and profile. Preserve a clear distinction between closing the client, releasing a model and stopping the daemon.

Run `cargo test -p lwie-cli` and `./scripts/check`. Exercise a case-sensitive and a case-insensitive filesystem, symlink aliases, several plausible models, scripted input, an already resident model, interruption in both modes and a restart. Verify the numbered choice using the [pseudo-terminal test](../scripts/service_test.py). Test the release binary after rebuilding with `./scripts/build`.
