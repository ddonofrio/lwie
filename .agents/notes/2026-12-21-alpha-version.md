# Start versioned alpha development at 0.1.0-alpha

The maintainer asked for the version to increase from now on, starting at `0.1.0` with an alpha suffix. Every component had stayed at `0.0.1` through ordinary development, so a build could not be told apart by its version.

The workspace, compute library and lock files moved to `0.1.0-alpha`. The service status and the module and engine versions follow the manifests. The [release guide](../../DEVELOPMENT.md#releases) now requires an increment with each change merged to `main`. This is the first version that includes the [published context window](2026-12-21-context-window.md). Benchmark records retain `0.0.1`, the version they measured.

Validation: the checks in `./scripts/check` on Linux. No tag or release was created.
